"""Local HTTP server for the EMGsim HTML/JS viewer."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser


class NoCacheHTTPRequestHandler(SimpleHTTPRequestHandler):
    """Serve project files with Cache-Control disabled so new runs load immediately."""

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the EMGsim viewer over HTTP.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host/IP to bind (use 0.0.0.0 for LAN/Tailscale)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind")
    parser.add_argument("--open", action="store_true", help="Open the viewer URL in the default browser")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    handler = partial(NoCacheHTTPRequestHandler, directory=str(project_root))
    server = ThreadingHTTPServer((args.host, args.port), handler)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{display_host}:{args.port}/viewer/"
    print(f"Serving EMGsim viewer on {args.host}:{args.port} -> {url} (Ctrl+C to stop)")

    if args.open:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down viewer server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
