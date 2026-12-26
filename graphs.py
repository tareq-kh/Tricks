#!/usr/bin/env python3
"""Shows graphs of the training in the browser, while it goes on.

    ./graphs.py          for this computer, also through SSH
    ./graphs.py --lan    other devices in your network can open them too
"""

import argparse
import getpass
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent


class Graphs(BaseHTTPRequestHandler):
    """Hands out the page, the logs, the networks and the table to play against them, and nothing else."""

    runs = ROOT / "runs"

    def trainings(self):
        """The names of all trainings, the one with the latest news first."""
        logs = sorted(self.runs.glob("*/log.txt"), key=lambda log: log.stat().st_mtime, reverse=True)
        return [log.parent.name for log in logs]

    def do_GET(self):
        name, _, file = unquote(self.path).lstrip("/").partition("/")
        if self.path == "/":
            self.answer("text/html; charset=utf-8", (ROOT / "graphs.html").read_bytes())
        elif self.path == "/trainings":
            self.answer("application/json", json.dumps(self.trainings()).encode())
        elif name in self.trainings() and file == "table":
            # The table takes the networks that lie next to it.
            self.answer("text/html; charset=utf-8", (ROOT / "trix.html").read_bytes())
        elif name in self.trainings() and file in ("log.txt", "network.trix"):
            path = self.runs / name / file
            if path.exists():
                kind = "text/plain; charset=utf-8" if file == "log.txt" else "application/octet-stream"
                self.answer(kind, path.read_bytes(), path.stat().st_mtime)
            else:
                self.send_error(404)
        else:
            self.send_error(404)

    def answer(self, kind, content, changed=None):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        if changed is not None:
            self.send_header("Last-Modified", self.date_time_string(changed))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, *_):
        pass


class Server(ThreadingMixIn, HTTPServer):
    """Browsers open some connections long before they use them, so one must not block the others."""

    daemon_threads = True


def start(host, port):
    """Takes the next free port."""
    for port in range(port, port + 20):
        try:
            return Server((host, port), Graphs)
        except OSError:
            continue
    raise SystemExit(f"No port from {port - 19} to {port} is free. Choose another one with --port.")


def main():
    parser = argparse.ArgumentParser(description="Shows graphs of the training in the browser.")
    parser.add_argument("--lan", action="store_true", help="other devices in your network can open them too")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs", type=Path, default=Graphs.runs, help="the folder with the trainings")
    options = parser.parse_args()
    Graphs.runs = options.runs
    server = start("" if options.lan else "127.0.0.1", options.port)
    port = server.server_port

    print(f"The graphs are at http://localhost:{port}", flush=True)
    connection = os.environ.get("SSH_CONNECTION", "").split()
    if options.lan:
        address = connection[2] if connection else socket.gethostname()
        print(f"On other devices in your network: http://{address}:{port}", flush=True)
    elif connection:
        ssh = f"-p {connection[3]} " if connection[3] != "22" else ""
        print("To open them on your own computer, first run this there:", flush=True)
        print(f"  ssh {ssh}-L {port}:127.0.0.1:{port} {getpass.getuser()}@{connection[2]}", flush=True)
    print("Stop with Ctrl+C. The training goes on without the graphs.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
