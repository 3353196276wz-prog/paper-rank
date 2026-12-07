"""Rebuild the judged CSFCube pool for the rerank experiment when the frozen data/ is absent.

The original project ships its frozen data separately (gitignored). This module downloads the
same pinned CSFCube source files and runs the project's own scripts/prepare_csfcube.py with a
separate destination, so the original data/, results/ and scripts/ are never written to.
"""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RERANK = ROOT / "rerank"
DATA = RERANK / "data"
CACHE = RERANK / "cache" / "sources"


def load_script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Blocked(Exception):
    """A mirror redirected to a host this network cannot reach."""


RAW_HOST = "https://raw.githubusercontent.com/"
NODES = ("gcore.jsdelivr.net", "testingcf.jsdelivr.net", "cdn.jsdelivr.net", "fastly.jsdelivr.net")


class BlockRawRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if newurl.startswith(RAW_HOST):
            raise Blocked(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def candidate_urls(revision, name):
    # raw.githubusercontent.com is unreachable from this network. jsDelivr serves the same pinned revision,
    # some of its nodes redirect licence files there, so the GitHub Contents API is the next fallback.
    for node in NODES:
        yield f"https://{node}/gh/iesl/CSFCube@{revision}/{name}"
    yield f"https://api.github.com/repos/iesl/CSFCube/contents/{name}?ref={revision}"


def download(url, attempts=3, timeout=45):
    opener = urllib.request.build_opener(BlockRawRedirect)
    for attempt in range(attempts):
        try:
            headers = {"User-Agent": "paper-rank-rerank-course/1.0"}
            if "api.github.com" in url:
                headers["Accept"] = "application/vnd.github.raw+json"
            with opener.open(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
                return response.read()
        except Blocked:
            return None
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                return None  # mirror refuses the file (size limit, rate limit); try the next source
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2 ** attempt)
    return None


def from_archive(revision, name):
    """Last resort: the whole repository archive at the pinned revision, read in memory."""
    archive = download(f"https://codeload.github.com/iesl/CSFCube/zip/{revision}", attempts=3, timeout=180)
    if not archive:
        return None
    with zipfile.ZipFile(io.BytesIO(archive)) as pack:
        try:
            return pack.read(f"CSFCube-{revision}/{name}")
        except KeyError:
            return None


def fetch_sources(prepare):
    revision = prepare.REVISION
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in prepare.sources():
        dest = CACHE / name
        if dest.is_file() and dest.stat().st_size:
            continue
        content = None
        for url in candidate_urls(revision, name):
            content = download(url)
            if content:
                break
        content = content or from_archive(revision, name)
        if not content:
            raise RuntimeError(f"Could not download {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(content)
        tmp.replace(dest)
        print(f"  fetched {name} ({len(content):,} bytes)", flush=True)


def build(source_cache, destination, citation_cache):
    prepare = load_script("prepare_csfcube", ROOT / "scripts" / "prepare_csfcube.py")
    fetch_sources(prepare)
    args = argparse.Namespace(source_cache=source_cache, destination=destination, citation_cache=citation_cache)
    prepare.run(args)
    return prepare


def frozen_digests():
    summary = ROOT / "results" / "summary.json"
    return json.loads(summary.read_text(encoding="utf-8"))["input_sha256"] if summary.is_file() else {}


def verify(destination):
    """Compare rebuilt files with the digests the original system recorded for its frozen inputs."""
    expected = frozen_digests()
    report = {}
    for name in ("queries.json", "qrels.json", "papers.json"):
        path = destination / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        report[name] = {"sha256": digest, "frozen_sha256": expected.get(name), "identical": digest == expected.get(name)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DATA)
    parser.add_argument("--citation-cache", type=Path, default=DATA / "openalex_snapshot.json")
    args = parser.parse_args()
    if (ROOT / "data" / "papers.json").is_file():
        print("Frozen data/papers.json is present; nothing to rebuild.")
        return
    prepare = build(CACHE, args.destination, args.citation_cache)
    report = verify(args.destination)
    for name, item in report.items():
        state = "identical to frozen" if item["identical"] else "DIFFERS from frozen"
        print(f"{name}: {state}")
    print("rebuilt in", args.destination, "from CSFCube revision", prepare.REVISION)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
