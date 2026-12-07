"""Install the pinned Paper-Agent worktree + course changes and serve its Vue/FastAPI workspace."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parent
REV="b0a04dda21d2c45218518512eaba8395852520ef"
REPO_URL="https://codeload.github.com/Tswoen/Paper-Agent/zip/"+REV
OVERRIDES=ROOT/"integration"/"upstream_changes"
MANIFEST=ROOT/"integration"/"upstream_files.json"
LINE_EDITS=ROOT/"integration"/"upstream_edits.json"
DEFAULT_CHECKOUT=ROOT/"work"/"upstream"/("Paper-Agent-"+REV)

def upstream_archive(area, index):
    archive = ROOT / "work" / "upstream-paper-agent.zip"
    if not archive.is_file():
        archive = area / "source.zip"
        request = urllib.request.Request(REPO_URL, headers={"User-Agent": "PaperRankCourse/1"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as output:
            shutil.copyfileobj(response, output)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != index["upstream_archive_sha256"]:
        raise ValueError("Upstream archive checksum mismatch.")
    return archive


def apply_line_edits(base, edit, item):
    """Rebuild a modified file without checking the upstream file into this project."""
    if (edit["base_sha256"] != item["base_sha256"] or edit["sha256"] != item["sha256"]
            or hashlib.sha256(base).hexdigest() != item["base_sha256"]):
        raise ValueError(f"Line edit hashes do not match the frozen upstream file {item['path']}")
    newline = {"lf": b"\n", "crlf": b"\r\n"}[edit["line_ending"]]
    lines = base.replace(b"\r\n", b"\n").split(b"\n")
    updated = []
    cursor = 0
    for start, end, replacements in edit["changes"]:
        if not cursor <= start <= end <= len(lines):
            raise ValueError(f"Overlapping or out-of-bounds line edit for {item['path']}")
        updated.extend(lines[cursor:start])
        updated.extend(line.encode("utf-8") for line in replacements)
        cursor = end
    updated.extend(lines[cursor:])
    return newline.join(updated)


def apply_changes(checkout, index):
    # Validate the whole plan before changing an existing user's checkout.
    operations = []
    with ExitStack() as stack:
        upstream = None
        edits = None

        def upstream_bytes(rel):
            nonlocal upstream
            if upstream is None:
                area = stack.enter_context(tempfile.TemporaryDirectory(dir=checkout.parent))
                archive = upstream_archive(Path(area), index)
                upstream = stack.enter_context(zipfile.ZipFile(archive))
            return upstream.read(f"Paper-Agent-{REV}/" + rel.as_posix())

        for item in [*index["files"], *index.get("retired", [])]:
            rel = Path(item["path"])
            target = (checkout / rel).resolve()
            if not target.is_relative_to(checkout.resolve()) or target == checkout.resolve():
                raise ValueError(f"Invalid override path {rel}")
            existing = target.read_bytes() if target.is_file() else None
            current = hashlib.sha256(existing).hexdigest() if existing is not None else None
            desired = item.get("sha256", item["base_sha256"])
            if current == desired:
                continue
            allowed = {item["base_sha256"], *item.get("previous_sha256s", [])}
            if "previous_sha256" in item:
                allowed.add(item["previous_sha256"])
            if current not in allowed:
                raise ValueError(f"Local edits detected at {rel}. Use a separate --checkout for setup.")
            data = None
            if "sha256" in item:
                local = OVERRIDES / rel
                if local.is_file():
                    data = local.read_bytes()
                else:
                    if edits is None:
                        edits = json.loads(LINE_EDITS.read_text(encoding="utf-8"))
                        if edits["version"] != 1 or edits["upstream_revision"] != index["upstream_revision"]:
                            raise ValueError("Line edits target a different upstream checkout.")
                    edit = edits["files"].get(rel.as_posix())
                    if edit is None or item["base_sha256"] is None:
                        raise FileNotFoundError(local)
                    base = existing if current == item["base_sha256"] else upstream_bytes(rel)
                    data = apply_line_edits(base, edit, item)
            elif desired is not None:
                data = upstream_bytes(rel)
            if data is not None and hashlib.sha256(data).hexdigest() != desired:
                raise ValueError(f"Damaged integration file {rel}")
            operations.append((target, data))
    for target, data in operations:
        if data is None:
            target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                output.write(data)
            Path(output.name).replace(target)

def bootstrap(checkout):
    manifest_bytes = MANIFEST.read_bytes()
    index = json.loads(manifest_bytes)
    if not (checkout/"main.py").is_file():
        if checkout.exists() and any(checkout.iterdir()):
            raise ValueError(f"Expected an empty destination at {checkout}.")
        checkout.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=checkout.parent,prefix=".paper-agent-") as tmp:
            area=Path(tmp);archive=upstream_archive(area,index)
            with zipfile.ZipFile(archive) as src:
                for name in src.namelist():
                    if not (area/name).resolve().is_relative_to(area.resolve()):raise ValueError(name)
                src.extractall(area)
            shutil.copytree(area/("Paper-Agent-"+REV),checkout,dirs_exist_ok=True)
    apply_changes(checkout, index)
    if not shutil.which("uv"):raise SystemExit("Install uv for Python, then run setup again.")
    subprocess.run(["uv","sync","--frozen","--python","3.12"],cwd=checkout,check=True)
    npm=shutil.which("npm.cmd" if os.name=="nt" else "npm")
    if not npm:raise SystemExit("Install Node.js 22+ with npm, then run setup again.")
    subprocess.run([npm,"ci","--no-audit","--no-fund"],cwd=checkout/"front",check=True)
    subprocess.run([npm,"run","build"],cwd=checkout/"front",check=True)
    (checkout/"front/dist/.course-revision").write_text(hashlib.sha256(manifest_bytes).hexdigest(), encoding="ascii")

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=["setup","serve"],nargs="?",default="serve")
    ap.add_argument("--port",type=int,default=8786)
    ap.add_argument("--checkout",type=Path,default=DEFAULT_CHECKOUT)
    ap.add_argument("--installed-only", action="store_true", help="Serve without downloading or rebuilding")
    args=ap.parse_args()
    checkout=args.checkout.resolve()
    py=checkout/(".venv/Scripts/python.exe" if os.name=="nt" else ".venv/bin/python")
    marker = checkout / "front/dist/.course-revision"
    installed = marker.read_text(encoding="ascii").strip() if marker.is_file() else None
    revision = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    needs_setup = installed != revision or not py.is_file() or not (checkout/"front/dist/index.html").is_file()
    if args.action == "setup" and args.installed_only:
        ap.error("--installed-only is for serve")
    if needs_setup and args.installed_only:
        raise SystemExit("Run workbench.py setup before starting this service.")
    if args.action == "setup" or needs_setup:
        bootstrap(checkout)
    if args.action=="setup":return
    env=os.environ.copy();env["PAPER_RANK_ROOT"]=str(ROOT)
    env["PYTHONPATH"]=os.pathsep.join([str(ROOT),str(checkout),env.get("PYTHONPATH","")])
    env["PYTHONIOENCODING"]="utf-8"
    base_url = f"http://127.0.0.1:{args.port}"
    print(f"Paper-Agent: {base_url}/sessions", flush=True)
    print(f"RDMA replay: {base_url}/sessions?walk=rdma", flush=True)
    print(f"FewRel replay: {base_url}/sessions?walk=fewrel", flush=True)
    raise SystemExit(subprocess.call([str(py),"-m","uvicorn","main:app","--host","127.0.0.1","--port",str(args.port)],cwd=checkout,env=env))
if __name__=="__main__":main()
