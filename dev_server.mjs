import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import askHandler from "./api/ask.js";

const envPath = path.join(process.cwd(), ".env");
if (fs.existsSync(envPath)) {
  for (const line of fs.readFileSync(envPath, "utf8").split("\n")) {
    const m = line.trim().match(/^([A-Za-z_][A-Za-z0-9_]*)=(.*)$/);
    if (m && !process.env[m[1]]) {
      process.env[m[1]] = m[2].trim().replace(/^["']|["']$/g, "");
    }
  }
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".svg": "image/svg+xml",
};

const server = http.createServer(async (req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (urlPath === "/api/ask") {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", async () => {
      req.body = raw;
      const wrappedRes = {
        status(code) {
          res.statusCode = code;
          return this;
        },
        json(obj) {
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          res.end(JSON.stringify(obj));
        },
      };
      await askHandler(req, wrappedRes);
    });
    return;
  }

  const filePath = path.join(
    process.cwd(),
    "public",
    urlPath === "/" ? "index.html" : urlPath.replace(/^\/+/, "")
  );
  if (fs.existsSync(filePath) && fs.statSync(filePath).isFile()) {
    const ext = path.extname(filePath);
    res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
    fs.createReadStream(filePath).pipe(res);
  } else {
    res.writeHead(404);
    res.end("Not found");
  }
});

server.listen(8004, () => {
  console.log("[VERA] Local preview running at http://localhost:8004");
});
