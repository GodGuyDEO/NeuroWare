#!/usr/bin/env python3
# neurotop bridge — serves the neural web display and the engine's live telemetry.
# stdlib only. GET / -> neurotop.html ; GET /state -> telemetry.json (no-store).
import http.server
import os
import socketserver

DIR = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("NEUROTOP_PORT", "8765"))


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=DIR, **k)

    def do_GET(self):
        if self.path.split("?")[0] in ("/", "/index.html"):
            self.path = "/neurotop.html"
        if self.path.split("?")[0] == "/state":
            try:
                with open(os.path.join(DIR, "telemetry.json"), "rb") as f:
                    data = f.read()
            except (FileNotFoundError, OSError):
                data = b'{"live":false}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()

    def log_message(self, *a):
        pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


if __name__ == "__main__":
    with Server(("127.0.0.1", PORT), Handler) as httpd:
        print(f"neurotop bridge: http://127.0.0.1:{PORT}  (serving {DIR})", flush=True)
        httpd.serve_forever()
