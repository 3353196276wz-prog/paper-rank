"""Serve only the offline review interface and frozen results on the loopback interface."""
import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
ROOT = Path(__file__).resolve().parent

class Viewer(SimpleHTTPRequestHandler):
    # Browsers enforce JavaScript MIME types for module imports, even on localhost.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def translate_path(self, path):
        p=unquote(urlsplit(path).path)
        data=p.startswith("/results/")
        base=ROOT/("results" if data else "web")
        name=p[len("/results/"):] if data else p.lstrip("/")
        if not name or name.endswith("/"):
            name += "index.html"
        if not data and name not in {"index.html", "app.js", "style.css"}:
            return str(base/"__missing__")
        target=(base/name).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            return str(base/"__missing__")
        return str(target)
    def end_headers(self):
        self.send_header("Cache-Control","no-store")
        super().end_headers()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port",type=int,default=8776)
    a=ap.parse_args()
    if not (ROOT/"results"/"catalog.json").is_file():
        ap.error("First run python run.py or extract the complete submission ZIP.")
    with ThreadingHTTPServer(("127.0.0.1",a.port),Viewer) as server:
        print(f"Open http://127.0.0.1:{a.port}",flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass
if __name__=="__main__":main()
