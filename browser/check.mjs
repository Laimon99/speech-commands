import { readFile, readdir, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium } from "../work/browser-tools/node_modules/playwright-core/index.mjs";
import { serve, site } from "./serve.mjs";

const full = process.argv.includes("--full");
const fixtures = "work/browser/fixtures/";
const reference = JSON.parse(await readFile(fixtures + "cases.json"));
const { server, url } = await serve();
const results = [],
  remote = [],
  requests = [];
const limits = { included: 1e-4, edge: 1e-4, resampled: 0.01, testing: 1e-4 };
const best = (a) => a.indexOf(Math.max(...a));
function compare(row, actual, ms) {
  const expected = row.probabilities;
  const delta = Math.max(...actual.map((p, i) => Math.abs(p - expected[i])));
  const label = reference.labels[best(actual)];
  const same = best(expected) === best(actual);
  const passed = actual.length === 12 && same && delta <= limits[row.group];
  results.push({
    id: row.id,
    group: row.group,
    delta,
    label,
    same,
    passed,
    ms,
    correct: row.truth ? label === row.truth : undefined,
  });
  if (!passed) console.error("Mismatch", row.id, delta, label, reference.labels[best(expected)]);
}

let browser;
try {
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "msedge",
    headless: true,
  });
  const page = await browser.newPage({ serviceWorkers: "block" });
  page.on("pageerror", (e) => console.error("Page error", e.message));
  page.on("console", (e) => {
    if (["error", "warning"].includes(e.type())) console.log(e.text().slice(0, 200));
  });
  await page.route("**/*", (route) => {
    const request = route.request();
    if (new URL(request.url()).origin !== url || request.method() !== "GET") {
      remote.push(request.url());
      return route.abort();
    }
    requests.push(new URL(request.url()).pathname);
    return route.continue();
  });
  await page.goto(url + "/probe.html");
  const setup = await page.evaluate(async () => {
    const start = performance.now();
    const api = await import("./engine.mjs");
    window.decode = api.decode;
    window.engine = await api.createEngine();
    window.classify = async (mono) => {
      const t = performance.now();
      const p = await engine.predict(mono);
      return [p, performance.now() - t];
    };
    return { ms: performance.now() - start, labels: engine.labels };
  });
  if (JSON.stringify(setup.labels) !== JSON.stringify(reference.labels)) throw Error("Label order");
  const initial = requests.length;
  for (const [name, n] of [
    ["included", 13],
    ["edge", 8],
    ["resampled", 39],
  ]) {
    if (reference.cases.filter((row) => row.group === name).length !== n)
      throw Error("Incomplete fixtures");
  }
  for (const row of reference.cases) {
    const bytes = (await readFile(row.path)).toString("base64");
    const [p, ms] = await page.evaluate(async (encoded) => {
      const input = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
      return classify(await decode(input.buffer));
    }, bytes);
    compare(row, p, ms);
  }
  const rejected = await page.evaluate(async () => {
    const invalid = [
      () => decode(new ArrayBuffer(0)),
      () => decode(new ArrayBuffer(12)),
      () => engine.predict(new Float32Array([NaN])),
      () => engine.predict(new Float32Array()),
    ];
    return (await Promise.allSettled(invalid.map((fn) => fn()))).filter(
      (x) => x.status === "rejected",
    ).length;
  });
  if (full) {
    const rows = JSON.parse(await readFile(fixtures + "testing.json"));
    const pcm = await readFile(fixtures + "testing.pcm");
    if (pcm.length !== 3081 * 32000 || rows.length !== 3081) throw Error("Partial test inputs");
    for (let start = 0; start < rows.length; start += 32) {
      const batch = pcm.subarray(start * 32000, (start + 32) * 32000).toString("base64");
      const out = await page.evaluate(async (encoded) => {
        const raw = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
        const values = new Int16Array(raw.buffer);
        const output = [];
        for (let i = 0; i < values.length; i += 16000) {
          output.push(
            await classify(Float32Array.from(values.subarray(i, i + 16000), (x) => x / 32768)),
          );
        }
        return output;
      }, batch);
      out.forEach(([p, ms], i) => compare({ ...rows[start + i], group: "testing" }, p, ms));
    }
  }
  const files = {};
  for (const f of await readdir(site)) files[f] = (await stat(join(site, f))).size;
  const sizes = Object.values(files);
  const groups = {};
  for (const group of Object.keys(limits)) {
    const data = results.filter((r) => r.group === group);
    if (!data.length) continue;
    groups[group] = {
      n: data.length,
      matched: data.filter((r) => r.same).length,
      maxError: Math.max(...data.map((r) => r.delta)),
      passed: data.filter((r) => r.passed).length,
      correct: group === "testing" ? data.filter((r) => r.correct).length : undefined,
    };
  }
  const times = results
    .slice(1)
    .map((r) => r.ms)
    .sort((a, b) => a - b);
  const summary = {
    browser: browser.version(),
    full,
    limits,
    groups,
    rejected,
    initMs: setup.ms,
    firstMs: results[0].ms,
    medianMs: times[Math.floor(times.length / 2)],
    p95Ms: times[Math.floor(times.length * 0.95)],
    requests,
    externalOrWrite: remote.length,
    afterLoad: requests.length - initial,
    files,
    bytes: sizes.reduce((a, b) => a + b, 0),
  };
  console.log(JSON.stringify(summary, null, 2));
  await writeFile(
    "work/browser/" + (full ? "full" : "quick") + ".json",
    JSON.stringify({ summary, results }, null, 2),
  );
  if (
    rejected !== 4 ||
    remote.length ||
    requests.length !== initial ||
    results.some((r) => !r.passed) ||
    sizes.length > 20000 ||
    Math.max(...sizes) > 25 * 1024 * 1024
  )
    process.exitCode = 1;
  const preview = {};
  for (const [mode, width, height] of [
    ["desktop", 1280, 920],
    ["narrow", 390, 844],
  ]) {
    await page.setViewportSize({ width, height });
    const started = Date.now();
    await page.goto(url);
    const seen = [];
    for (const [key, label] of [
      ["stop", "Stop"],
      ["up", "Up"],
      ["down", "No"],
    ]) {
      if (key !== "stop") await page.locator("[data-key=" + key + "]").click();
      await page.waitForFunction(
        (expected) => document.querySelector("#prediction").textContent === expected,
        label,
        { timeout: 10000 },
      );
      if (key === "stop") preview[mode] = { readyMs: Date.now() - started, seen };
      await page.locator("#play").click();
      seen.push(await page.locator("#bars .line").first().innerText());
      if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth))
        throw Error("Overflow");
      if (key === (mode === "desktop" ? "stop" : "down")) {
        await page.screenshot({ path: "work/browser/" + mode + ".png", fullPage: true });
      }
    }
  }
  await writeFile("work/browser/preview.json", JSON.stringify({ preview, remote }, null, 2));
  console.log(preview);
  if (remote.length) throw Error("Unexpected preview network activity");
} finally {
  await browser?.close();
  server.close();
}
