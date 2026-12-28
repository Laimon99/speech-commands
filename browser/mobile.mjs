import { webkit, devices } from "../work/browser-tools/node_modules/playwright-core/index.mjs";
import { serve } from "./serve.mjs";
import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";

const live = process.argv.includes("--live");
const { server, url } = live ? { url: "https://speech-commands.trail-seahorse.workers.dev" } : await serve();
let browser;
try {
  browser = await webkit.launch({ headless: true });
  const page = await browser.newPage({
    ...devices["iPhone 13"],
    deviceScaleFactor: 1,
    reducedMotion: "reduce",
    serviceWorkers: "block",
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (e) => {
    if (e.type() === "error") console.log(e.text().slice(0, 200));
  });
  await page.route("**/*", (route) => {
    const req = route.request();
    if (new URL(req.url()).origin !== url || req.method() !== "GET") {
      errors.push(req.url());
      return route.abort();
    }
    return route.continue();
  });
  const result = { version: browser.version(), viewport: page.viewportSize(), cases: [] };
  const expect = async (word) => {
    await page.locator("#out").waitFor({ timeout: live ? 45000 : 15000 });
    const label = await page.textContent("#prediction");
    assert.equal(label, word);
    const score = await page.textContent("#confidence");
    result.cases.push([word, score]);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  };
  await page.goto(live ? url + "/original" : url);
  await expect("Stop");
  await page.tap("[data-key=up]");
  await expect("Up");
  await page.tap("[data-key=down]");
  await expect("No");
  await page.tap('[data-snr="0"]');
  await expect("Down");
  const start = Date.now();
  await page.tap("#original");
  await page.waitForFunction(
    () => document.querySelector("#original span").textContent === "Play original",
  );
  result.audioMs = Date.now() - start;
  assert.equal(await page.isVisible("#error"), false);
  assert.ok(result.audioMs > 750);
  await page.tap("#play");
  await page.waitForFunction(() => document.querySelector("#play span").textContent === "Play mix");
  assert.equal(await page.isVisible("#error"), false);
  await page.evaluate(() => scrollTo(0, 0));
  await page.screenshot({ path: live ? "work/browser/live-webkit.png" : "work/browser/webkit.png", fullPage: true });
  await page.tap("[data-mode=upload]");
  await page.setInputFiles("#file", "work/browser/fixtures/stop-rate-44100.wav");
  await expect("Stop");
  await page.tap("summary");
  assert.equal(await page.locator("#all .line").count(), 12);
  await page.tap("#aboutOpen");
  await page.tap("#close");
  await page.tap("#infoFoot");
  const links = page.locator("#resources a");
  assert.equal(await links.count(), 3);
  for (const link of await links.all()) await link.tap({ trial: true });
  assert.ok(await page.locator("dialog").evaluate((d) => d.scrollWidth <= d.clientWidth));
  await page.tap("#close");
  assert.deepEqual(errors, []);
  console.log(result);
  await writeFile(live ? "work/browser/live-webkit.json" : "work/browser/webkit.json", JSON.stringify(result, null, 2));
} finally {
  await browser?.close();
  server?.close();
}
