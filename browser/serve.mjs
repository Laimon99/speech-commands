import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { resolve, join } from "node:path";

export const site = fileURLToPath(new URL("../work/browser/site/", import.meta.url));
export async function serve(port = 0) {
  const types = {
    mjs: "text/javascript",
    wasm: "application/wasm",
    json: "application/json",
    wav: "audio/wav",
    html: "text/html; charset=utf-8",
    css: "text/css",
    png: "image/png",
    woff2: "font/woff2",
    txt: "text/plain",
  };
  const server = createServer(async (req, res) => {
    const file = req.url === "/" ? "index.html" : req.url.slice(1);
    if (!/^[\w-]+(?:\.[\w-]+)+$/.test(file) || req.method !== "GET") {
      res.writeHead(404).end();
      return;
    }
    try {
      const bytes = await readFile(join(site, file));
      res
        .writeHead(200, {
          "Content-Type": types[file.split(".").pop()] || "application/octet-stream",
          "Content-Length": bytes.length,
          "Cache-Control": "no-store",
          "Content-Security-Policy":
            "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self' blob:; object-src 'none'; base-uri 'none'",
        })
        .end(bytes);
    } catch {
      res.writeHead(404).end();
    }
  });
  await new Promise((ok, fail) => server.once("error", fail).listen(port, "127.0.0.1", ok));
  return { server, url: "http://127.0.0.1:" + server.address().port };
}

if (resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log((await serve(Number(process.argv[2] ?? 4174))).url);
}
