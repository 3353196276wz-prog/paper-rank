"""Resolve the rebuilt papers to OpenAlex reference lists with the project's own resolver.

The frozen course data carries an OpenAlex snapshot that is not in this checkout, so the original
graph lanes cannot be rerun on a bare rebuild. scripts/fetch_openalex_graph.py aborts on the first
HTTP 429 and OpenAlex throttles anonymous callers; this driver wraps its fetch() with retries and
leaves the script itself untouched. OpenAlex keeps changing, so the result is a *new* snapshot.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "rerank" / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers", type=Path, default=DATA / "papers.json")
    parser.add_argument("--output", type=Path, default=DATA / "openalex_snapshot.json")
    parser.add_argument("--http-cache", type=Path, default=ROOT / "rerank" / "cache" / "openalex")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("fetch_openalex_graph", ROOT / "scripts" / "fetch_openalex_graph.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    original = script.fetch

    def retrying(parameters, directory):
        for attempt in range(8):
            try:
                return original(parameters, directory)
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 7:
                    raise
                print(f"  HTTP {exc.code}, retry {attempt + 1}", flush=True)
            except (urllib.error.URLError, TimeoutError, OSError):
                if attempt == 7:
                    raise
                print(f"  network error, retry {attempt + 1}", flush=True)
            time.sleep(min(90, 4 * 2 ** attempt))

    script.fetch = retrying
    script.gather(argparse.Namespace(
        papers=args.papers, output=args.output, http_cache=args.http_cache,
        batch_size=55, workers=args.workers, title_limit=0,
    ))
    snapshot = json.loads(args.output.read_text(encoding="utf-8"))
    print("snapshot:", snapshot["counts_by_method"], "papers without match:", snapshot["papers_without_match"])


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
