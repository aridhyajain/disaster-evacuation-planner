"""Serve the replay website on localhost.

Usage (from the project folder):
    python -m web.serve                 # http://localhost:8000/web/index.html, opens the browser
    python -m web.serve --port 9000 --no-browser

The project folder is the web root, so the page can show the result plots from docs/results/.
See web/serve.txt.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = "web/index.html"


def make_server(port: int = 8000, host: str = "127.0.0.1") -> http.server.ThreadingHTTPServer:
    """A static file server rooted at the project folder. port=0 picks a free port."""
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))
    return http.server.ThreadingHTTPServer((host, port), handler)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the replay website on localhost.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = parser.parse_args(argv)
    server = make_server(args.port)
    url = f"http://localhost:{server.server_address[1]}/{PAGE}"
    print(f"Serving {ROOT} -- open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
