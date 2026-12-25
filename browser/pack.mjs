// Stage only reviewed public files. Never publish the repository or the full test directory.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { lstat, mkdir, readdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { site } from "./serve.mjs";

const files = [
  "audio.mjs", "boot.mjs", "capture.mjs", "command.onnx", "credits.html",
  "engine.mjs", "filters.bin", "hann.bin", "index.html", "inter.woff2",
  "lab.css", "lab.mjs", "labels.json", "render.mjs", "social-preview.png",
  "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm", "ort.wasm.min.mjs",
  "code-license.txt", "inter-license.txt", "ort-license.txt", "ort-notices.txt",
  ...["stop","up","down"].flatMap((key) =>
    [".wav", "-noise.bin", "-20.wav", "-10.wav", "-0.wav"].map((suffix) => key + suffix)),
  "_headers",
];
const dest = join(site, "..", "publish");
await mkdir(dest, {recursive: true});
assert.ok((await lstat(dest)).isDirectory());
for (const item of await readdir(dest, {withFileTypes: true})) {
  assert.ok(item.isFile() && files.includes(item.name), "Review extra file " + item.name);
}
const manifest = {};
let total = 0;
assert.ok(files.length <= 20000);
for (const file of files) {
  const src = file === "_headers" ? new URL("_headers", import.meta.url) : join(site, file);
  assert.ok((await lstat(src)).isFile());
  const buf = await readFile(src);
  assert.ok(buf.length > 0 && buf.length <= 25 * 1024 ** 2, file);
  await writeFile(join(dest, file), buf);
  if (file !== "_headers") {
    manifest[file] = createHash("sha256").update(buf).digest("hex");
    total += buf.length;
  }
}
await writeFile(join(dest, "..", "publication.json"), JSON.stringify(manifest, null, 2));
console.log({ assets: Object.keys(manifest).length, bytes: total, model: manifest["command.onnx"] });
