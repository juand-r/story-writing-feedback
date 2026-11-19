"""Static file server with HTTP basic auth, for Railway (the story-writing-feedback review dashboard).

Copied from the AI-Research-Index corpus browser (jdr-scratch/viz/server.py), minus its
HuggingFace data bootstrap: this dashboard's data ships inside the image (site/data/).

Env vars:
  BASIC_AUTH_USER / BASIC_AUTH_PASS  — required; server refuses to start
                                       without them (no auth = no serve).
  PORT                               — set by Railway (default 8080).

Run locally:
  BASIC_AUTH_USER=x BASIC_AUTH_PASS=y python server.py
"""

import base64
import email.utils
import gzip
import os
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SITE = Path(__file__).resolve().parent / "site"
# gzip these on the fly (story JSONs compress ~3-4x)
COMPRESSIBLE = {".json", ".js", ".css", ".html", ".svg"}


class AuthHandler(SimpleHTTPRequestHandler):
    expected: str = ""

    def _authed(self) -> bool:
        if self.headers.get("Authorization", "") == self.expected:
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="story-writing-feedback"')
        self.end_headers()
        self.wfile.write(b"Authentication required.")
        return False

    def do_GET(self):
        if not self._authed():
            return
        p = Path(self.translate_path(self.path))
        if p.is_dir():
            p = p / "index.html"
        if p.suffix in COMPRESSIBLE and p.is_file() and "gzip" in self.headers.get("Accept-Encoding", ""):
            mtime = p.stat().st_mtime
            ims = self.headers.get("If-Modified-Since")
            if ims:
                try:
                    if email.utils.parsedate_to_datetime(ims).timestamp() >= int(mtime):
                        self.send_response(304)
                        self.end_headers()
                        return
                except (ValueError, TypeError):
                    pass
            body = gzip.compress(p.read_bytes(), 6)
            self.send_response(200)
            self.send_header("Content-Type", self.guess_type(str(p)))
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Last-Modified", self.date_time_string(int(mtime)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_HEAD(self):
        # reviewers 2026-08-11: inherited do_HEAD served unauthenticated,
        # leaking file existence + Content-Length on the private site
        if self._authed():
            super().do_HEAD()

    def end_headers(self):
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        # private (no shared caches) but REVALIDATABLE: the old no-store
        # forced a full re-download of every multi-MB JSON on every visit
        # (2026-08-13, root cause of "slow on both railway and local");
        # no-cache still requires an If-Modified-Since check each time,
        # so deploys are picked up immediately via 304-vs-200.
        self.send_header("Cache-Control", "private, no-cache")
        super().end_headers()


def main() -> None:
    user, pw = os.environ.get("BASIC_AUTH_USER"), os.environ.get("BASIC_AUTH_PASS")
    if not user or not pw:
        sys.exit("Refusing to start: set BASIC_AUTH_USER and BASIC_AUTH_PASS.")
    AuthHandler.expected = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
    port = int(os.environ.get("PORT", "8080"))
    handler = partial(AuthHandler, directory=str(SITE))
    print(f"serving {SITE} on :{port} (basic auth on)")
    ThreadingHTTPServer(("0.0.0.0", port), handler).serve_forever()


if __name__ == "__main__":
    main()
