import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { chromium } from "../work/browser-tools/node_modules/playwright-core/index.mjs";
import { serve } from "./serve.mjs";

const live = process.argv.includes("--live");
const publicOrigin = "https://speech-commands.trail-seahorse.workers.dev";
const { server, url } = live ? { url: publicOrigin } : await serve();
const entry = live ? url + "/original" : url;
const base = "work/browser/",
  fixtures = base + "fixtures/";
const reference = JSON.parse(await readFile(fixtures + "noise.json"));
const micFile = resolve("artifacts/demo/stop_scv1-027920.wav");
const errors = [],
  network = [],
  accessibility = [],
  issues = [];
const checks = {};
const desktop = { width: 1366, height: 940 };

// Check what a link crawler receives, without running the application.
async function checkSocialPreview(browser) {
  const preview = await browser.newPage({ javaScriptEnabled: false });
  try {
    await preview.goto(entry);
    const meta = async (key) => {
      const attr = key.startsWith("og:") ? "property" : "name";
      const tag = preview.locator(`head meta[${attr}="${key}"]`);
      assert.equal(await tag.count(), 1, key);
      const value = await tag.getAttribute("content");
      assert.ok(value?.trim(), key);
      return value;
    };
    const canonical = await preview.locator('head link[rel="canonical"]').getAttribute("href");
    assert.equal(canonical, publicOrigin + "/");
    assert.equal(await meta("og:url"), canonical);
    assert.equal(await meta("og:type"), "website");
    assert.equal(await meta("twitter:card"), "summary_large_image");
    for (const key of ["title", "description", "image", "image:alt"]) {
      assert.equal(await meta("twitter:" + key), await meta("og:" + key), key);
    }
    const image = new URL(await meta("og:image"));
    assert.equal(image.href, canonical + "social-preview.png");
    assert.equal(await meta("og:image:type"), "image/png");
    assert.equal(await meta("og:image:width"), "1200");
    assert.equal(await meta("og:image:height"), "630");
    // Test the local build before the new image exists on the public host.
    const response = await preview.goto(url + image.pathname);
    assert.equal(response.status(), 200);
    assert.equal(response.headers()["content-type"], "image/png");
    const size = await preview.locator("img").evaluate((img) => [img.naturalWidth, img.naturalHeight]);
    assert.deepEqual(size, [1200, 630]);
    return size;
  } finally {
    await preview.close();
  }
}

let browser;
try {
  browser = await chromium.launch({
    channel: process.env.BROWSER_CHANNEL || "msedge",
    headless: true,
    args: ["--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + micFile],
  });
  const context = await browser.newContext({
    viewport: desktop,
    serviceWorkers: "block",
    acceptDownloads: true,
  });
  await context.grantPermissions(["microphone"], { origin: url });
  await context.addInitScript({ path: "work/browser-tools/node_modules/axe-core/axe.min.js" });
  const page = await context.newPage();
  page.setDefaultTimeout(live ? 45000 : 10000);
  page.on("pageerror", (error) => errors.push(String(error)));
  let failModel = false,
    slow = false;
  await page.route("**/*", async (route) => {
    const req = route.request(),
      path = new URL(req.url());
    if (path.origin !== url || req.method() !== "GET" || req.postData() || path.search) {
      network.push(req.url());
      return route.abort();
    }
    if (path.pathname === "/command.onnx" && failModel) return route.abort();
    if (slow && path.pathname.endsWith(".wasm")) await new Promise((r) => setTimeout(r, 2200));
    return route.continue();
  });
  const click = (selector) => page.locator(selector).click();
  const mode = (key) => click('[data-mode="' + key + '"]');
  const noise = (key) => click('[data-snr="' + key + '"]');
  const ready = () => page.locator("#out").waitFor({ state: "visible" });
  const screen = async (key) => {
    await page.mouse.move(0, 0);
    await page.evaluate(async () => {
      await document.fonts.ready;
      window.scrollTo(0, 0);
    });
    await page.screenshot({ path: base + (live ? "live-" : "") + key + ".png", fullPage: true, animations: "disabled" });
  };
  const axe = async (name) => {
    const result = await page.evaluate(async () => {
      const { violations, passes } = await window.axe.run(document, {
        runOnly: { type: "tag", values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"] },
      });
      return {
        rules: passes.length,
        violations: violations.map((v) => [v.id, v.nodes.map((n) => [n.target, n.failureSummary])]),
      };
    });
    accessibility.push([name, result.rules, result.violations.length]);
    if (result.violations.length) {
      issues.push([name, result.violations]);
      console.log(name, JSON.stringify(result.violations).slice(0, 320));
    }
  };
  const started = Date.now();
  await page.goto(entry);
  await ready();
  checks.readyMs = Date.now() - started;
  console.log("First result (ms)", checks.readyMs);
  assert.equal(await page.textContent("#prediction"), "Stop");
  assert.equal(await page.textContent("#confidence"), "99.53%");
  await screen("lab");
  await axe("examples");
  checks.socialPreview = await checkSocialPreview(browser);
  console.log("Testing noise outputs");
  let maxP = 0,
    maxSample = 0;
  assert.equal(reference.length, 9);
  for (const row of reference) {
    await click('[data-key="' + row.key + '"]');
    await ready();
    await noise(row.snr);
    await ready();
    const pcm = await readFile(fixtures + row.key + "-" + row.snr + ".pcm");
    const result = await page.evaluate(
      async ({ row, expected }) => {
        const { mix, windowAt } = await import("./audio.mjs");
        const { openWav } = await import("./engine.mjs");
        const data = async (name) => (await fetch(name)).arrayBuffer();
        const actual = mix(
          await windowAt(await openWav(await data(row.key + ".wav")), 0),
          new Float32Array(await data(row.key + "-noise.bin")),
          row.snr,
        );
        const ref = new Float32Array(
          Uint8Array.from(atob(expected), (c) => c.charCodeAt(0)).buffer,
        );
        return Math.max(...actual.map((v, i) => Math.abs(v - ref[i])));
      },
      { row, expected: pcm.toString("base64") },
    );
    maxSample = Math.max(maxSample, result);
    if ((await page.locator("#details").getAttribute("open")) === null) await click("summary");
    const pending = page.waitForEvent("download");
    await click("#save");
    const download = await pending;
    const json = JSON.parse(await readFile(await download.path()));
    assert.equal(json.snrDb, row.snr);
    assert.equal(json.word, row.key);
    assert.equal(json.prediction, json.labels[row.p.indexOf(Math.max(...row.p))]);
    assert.equal(json.probabilities.length, 12);
    maxP = Math.max(maxP, ...row.p.map((p, i) => Math.abs(p - json.probabilities[i])));
    await download.delete();
  }
  console.log({ maxP, maxSample });
  assert.ok(maxP <= 1e-4 && maxSample <= 1e-5);
  checks.noise = { n: 9, maxP, maxSample };
  await click("#original");
  await click("#play");
  await page.waitForFunction(() =>
    document.querySelector("#play").textContent.includes("Play mix"),
  );
  await axe("details");
  await screen("details");
  assert.equal(await page.locator("#all .line").count(), 12);
  assert.ok(
    await page.evaluate(
      () =>
        new Set(document.querySelector("canvas").getContext("2d").getImageData(0, 0, 490, 200).data)
          .size > 50,
    ),
  );
  await click("summary");
  await click("#infoOpen");
  const repository = "https://github.com/Laimon99/speech-commands";
  assert.deepEqual(
    await page.locator('#resources a[target="_blank"][rel~="noreferrer"]').evaluateAll(
      (links) => links.map((link) => [link.textContent, link.href]),
    ),
    [
      ["GitHub repository", repository],
      ["Final report", `${repository}/blob/main/docs/final_report.md`],
      ["Model card", `${repository}/blob/main/docs/model_card.md`],
    ],
  );
  await axe("about");
  await click("#close");
  await page.locator("#aboutOpen").focus();
  await page.keyboard.press("Enter");
  await page.locator("dialog[open]").waitFor();
  await axe("help");
  await page.keyboard.press("Escape");
  assert.equal(await page.evaluate(() => document.activeElement.id), "aboutOpen");
  await page.locator('[data-key="up"]').focus();
  await page.keyboard.press("Space");
  await ready();
  assert.equal(await page.textContent("#prediction"), "Up");
  await page.keyboard.press("Tab");
  assert.equal(await page.evaluate(() => document.activeElement.dataset.key), "down");
  checks.keys = true;
  console.log("Testing uploads");
  await mode("upload");
  const upload = (file) => page.locator("#file").setInputFiles(file);
  for (const name of ["short", "long", "stereo", "silence", "rate-48000"]) {
    await upload(fixtures + (name.startsWith("rate") ? "stop-" + name : name) + ".wav");
    await ready();
    assert.equal(await page.textContent("#verdict"), "");
    if (name === "short") assert.match(await page.textContent("#guidance"), /padded/);
    if (name === "long") {
      await page.locator("#start").focus();
      await page.keyboard.press("End");
      await ready();
      assert.equal(await page.inputValue("#start"), "16000");
      await noise(10);
      await ready();
      await axe("long upload");
      await screen("uploaded");
    }
    if (name === "silence") {
      const raw = JSON.parse(await readFile(fixtures + "cases.json"));
      const target = raw.cases.find((r) => r.id === "silence").probabilities;
      assert.equal(
        (await page.textContent("#prediction")).toLowerCase(),
        raw.labels[target.indexOf(Math.max(...target))],
      );
      assert.match(await page.textContent("#note"), /No signal/);
    }
  }
  for (const [name, bytes] of [
    ["bad.mp3", 1],
    ["empty.wav", 0],
    ["broken.wav", 86],
    ["large.wav", 20971521],
  ]) {
    await upload({ name, mimeType: "audio/wav", buffer: Buffer.alloc(bytes) });
    await page.locator("#error").waitFor();
    assert.equal(await page.isVisible("#out"), false);
  }
  await axe("invalid upload");
  const file = await readFile(micFile);
  await page.evaluate((encoded) => {
    const bin = Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
    const dataTransfer = new DataTransfer();
    dataTransfer.items.add(new File([bin], "drop.wav", { type: "audio/wav" }));
    document
      .querySelector("#drop")
      .dispatchEvent(new DragEvent("drop", { dataTransfer, bubbles: true }));
  }, file.toString("base64"));
  await ready();
  assert.equal(await page.textContent("#prediction"), "Stop");
  await click("#clear");
  assert.equal(await page.isVisible("#clip"), false);
  checks.files = true;
  console.log("Testing simulated microphone");
  await mode("record");
  const commandsVisible = async () => {
    const commands = page.locator("#commands li");
    assert.deepEqual(await commands.allTextContents(),
      ["Yes", "No", "Up", "Down", "Left", "Right", "On", "Off", "Stop", "Go"]);
    assert.ok(await commands.evaluateAll((items) => items.every((item) => {
      const box = item.getBoundingClientRect();
      return box.width > 0 && box.height > 0 && box.left >= 0 &&
        box.right <= innerWidth && item.scrollWidth <= item.clientWidth;
    })));
  };
  await commandsVisible();
  await axe("record");
  await click("#mic");
  await page.waitForFunction(() =>
    document.querySelector("#mic").textContent.includes("Stop recording"),
  );
  await commandsVisible();
  await screen("listening");
  await ready();
  await commandsVisible();
  await screen("recorded");
  assert.match(await page.textContent("#filename"), /Voice recording/);
  assert.ok(await page.isVisible("#window"));
  await click("#mic");
  await page.waitForFunction(() =>
    document.querySelector("#mic").textContent.includes("Stop recording"),
  );
  await page.waitForTimeout(360);
  await page.setViewportSize({ width: 390, height: 844 });
  await commandsVisible();
  await screen("listening-mobile");
  await click("#mic");
  await page.setViewportSize(desktop);
  await ready();
  await click("#mic");
  await mode("examples");
  await ready();
  await page.evaluate(() =>
    Object.defineProperty(navigator, "mediaDevices", { value: undefined, configurable: true }),
  );
  await mode("record");
  await click("#mic");
  await page.locator("#error").waitFor();
  assert.match(await page.textContent("#error"), /unavailable/);
  checks.unavailable = true;
  await context.clearPermissions();
  await context.grantPermissions([], { origin: url });
  await page.reload();
  await ready();
  console.log(
    "mic permission",
    await page.evaluate(
      async () => (await navigator.permissions.query({ name: "microphone" })).state,
    ),
  );
  await mode("record");
  await click("#mic");
  await page.locator("#error").waitFor();
  assert.match(await page.textContent("#error"), /permission denied/);
  await mode("examples");
  await ready();
  checks.liveCommands = true;
  checks.fakeMic = true;
  console.log("Testing sizes");
  for (const width of [320, 360, 390, 430, 768, 820, 1024, 1366]) {
    await page.setViewportSize({ width, height: 844 });
    await click('[data-key="down"]');
    await ready();
    await noise("10");
    await ready();
    assert.ok(
      await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),
      "overflow " + width,
    );
    if (width === 390 || width === 820) {
      await screen(width === 390 ? "phone" : "tablet");
      await axe("width" + width);
    }
    await mode("record");
    await commandsVisible();
    await mode("upload");
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await mode("examples");
    await ready();
  }
  checks.layout = true;
  slow = true;
  await page.goto(entry, { waitUntil: "domcontentloaded" });
  assert.ok(await page.isDisabled("#pick"));
  await page.getByText(/about 16 MiB/).waitFor();
  await ready();
  slow = false;
  failModel = true;
  await page.reload();
  await page.locator("#failure").waitFor();
  failModel = false;
  await click("#reload");
  await ready();
  checks.recovery = true;
  assert.deepEqual(network, []);
  assert.deepEqual(errors, []);
  const report = { checks, accessibility, network, errors, issues };
  console.log(JSON.stringify(report));
  await writeFile(base + (live ? "live-interface.json" : "interface.json"), JSON.stringify(report, null, 2));
  assert.equal(issues.length, 0);
} finally {
  await browser?.close();
  server?.close();
}
