"""零依赖本地 HTTP 服务，为单页聊天界面提供 API。"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .engine import Engine

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


def build_handler(engine: Engine):
    class Handler(BaseHTTPRequestHandler):
        server_version = "EvoMind/1.0"

        def _send(self, status: int, payload, content_type: str = "application/json; charset=utf-8") -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if not length:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                return {}

        def do_OPTIONS(self) -> None:
            self._send(204, b"")

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                index = WEB_DIR / "index.html"
                if index.exists():
                    self._send(200, index.read_bytes(), "text/html; charset=utf-8")
                else:
                    self._send(404, {"error": "web/index.html 不存在"})
                return
            if path == "/api/stats":
                self._send(200, engine.stats())
                return
            if path == "/api/queue":
                status = parse_qs(urlparse(self.path).query).get("status", [None])[0]
                self._send(200, {"items": engine.list_queue(status)})
                return
            self._send(404, {"error": "未知路径"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            body = self._body()
            try:
                if path == "/api/ask":
                    self._send(200, engine.answer(body.get("question", "")))
                elif path == "/api/learn":
                    item = engine.learn(
                        body.get("question", ""),
                        body.get("answer", ""),
                        body.get("tags") or [],
                    )
                    self._send(200, {"item": item, "stats": engine.stats()})
                elif path == "/api/correct":
                    item = engine.correct(
                        body.get("id", ""), body.get("answer", ""), body.get("reason", "")
                    )
                    self._send(200, {"item": item, "stats": engine.stats()})
                elif path == "/api/approve":
                    self._send(200, {"item": engine.approve(body.get("id", "")), "stats": engine.stats()})
                elif path == "/api/reject":
                    self._send(200, {"ok": engine.reject(body.get("id", ""))})
                elif path == "/api/train":
                    self._send(200, {"train": engine.train(), "stats": engine.stats()})
                elif path == "/api/eval":
                    self._send(200, engine.evaluate())
                else:
                    self._send(404, {"error": "未知接口"})
            except (KeyError, ValueError) as exc:
                self._send(400, {"error": str(exc)})

        def log_message(self, fmt, *args) -> None:
            pass

    return Handler


def serve(engine: Engine, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), build_handler(engine))
    print(f"EvoMind 已启动：http://{host}:{port}")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
