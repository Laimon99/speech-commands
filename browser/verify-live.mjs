import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";

const origin = "https://speech-commands.trail-seahorse.workers.dev";
const { homepage } = JSON.parse(await readFile("docs/github.json", "utf8"));
const redirect = await fetch(origin + "/", { redirect: "manual" });
assert.equal(redirect.status, 302);
assert.equal(redirect.headers.get("location"), homepage);
const project = await fetch(homepage);
assert.equal(project.status, 200);
assert.equal(project.url, homepage);
assert.match(await project.text(), /href="\/lab\/speech\/credits"/);

const expected = JSON.parse(await readFile("work/browser/publication.json"));
const checked = {}, pending = Object.entries(expected);
async function verify() {
  while (pending.length) {
    const [name, hash] = pending.shift();
    const response = await fetch(origin + "/" + (name === "index.html" ? "original" : name));
    assert.equal(new URL(response.url).origin, origin);
    assert.equal(response.status, 200, name);
    if (name === "index.html") {
      assert.match(response.headers.get("content-security-policy"), /connect-src 'self'/);
      assert.match(response.headers.get("permissions-policy"), /microphone=\(self\)/);
    }
    const bytes = await response.arrayBuffer();
    assert.equal(createHash("sha256").update(new Uint8Array(bytes)).digest("hex"), hash, name);
    checked[name] = bytes.byteLength;
  }
}
await Promise.all(Array.from({ length: 4 }, verify));
for (const name of ["probe.html", "noise-sources.json", "publication.json", "_headers"]) {
  const response = await fetch(origin + "/" + name);
  assert.equal(response.status, 404, name);
}
console.log("Verified identical public assets", Object.keys(checked).length,
  Object.values(checked).reduce((a,b) => a+b, 0), "bytes and four exclusions");
await writeFile("work/browser/live-assets.json", JSON.stringify(checked, null, 2));
