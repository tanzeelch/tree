"""
app.py
------
Minimal zero-dependency Python 3 server for the mobile-first 9:16 live
60 FPS Moonlit Bloom interactive webpage.

Binds to 0.0.0.0 so you can open it directly on a phone on the same Wi-Fi.
"""

from __future__ import annotations

import functools
import http.server
import os
import socket
import socketserver
import threading
import webbrowser

HOST = "0.0.0.0"
PREFERRED_PORTS = (8080, 8000, 8081, 0)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def pick_port() -> int:
    for port in PREFERRED_PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((HOST, port))
                return s.getsockname()[1]
            except OSError:
                continue
    return 0


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    handler = functools.partial(QuietHandler, directory=base_dir)
    port = pick_port()
    socketserver.TCPServer.allow_reuse_address = False

    with socketserver.TCPServer((HOST, port), handler) as httpd:
        actual_port = httpd.server_address[1]
        local_ip = get_local_ip()
        desktop_url = f"http://127.0.0.1:{actual_port}/"
        mobile_url = f"http://{local_ip}:{actual_port}/"
        print(f"Moonlit Bloom running!")
        print(f"  Desktop: {desktop_url}")
        print(f"  Mobile (same Wi-Fi): {mobile_url}")
        print("Press Ctrl+C to stop.")
        threading.Timer(0.35, lambda: webbrowser.open(desktop_url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
