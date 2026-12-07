"""Create the allowlisted course submission and audit a freshly extracted copy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT=Path(__file__).resolve().parents[1]
NAME="论文推荐-完整提交包.zip"
CODE=("ranker.py","run.py","serve.py","fetch_topics.py","paper_agent_bridge.py","workbench.py",
      "test_ranker.py","Start-Demo.ps1","README.md","PROTOCOL.md","DEPLOYMENT.md")
VALIDATION = {
    "audit.json": "work/audit.json",
    "classroom_replay.json": "work/demo_replay_validation.json",
    "slides_validation.json": "work/slides/validation.json",
}
CHECK_SOURCE=("OpenAlex-reference-responses.zip","CSFCube-pinned-source.zip")
RDMA_SNAPSHOT = "results/walk/rdma.json"
FORBIDDEN={"node_modules",".git",".venv","__pycache__","dist","logs","work","vendor"}


def sha(content):
    return hashlib.sha256(content).hexdigest()

def deliverable_dir(root):
    original = root / "deliverables"
    classroom = original / "课堂定稿"
    return classroom if classroom.is_dir() else original


def files(root):
    included={}
    def add(name,path=None):
        path=path if path else root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        if name in included and included[name]!=path:
            raise ValueError(f"Duplicate submission path {name}")
        included[name]=path
    for name in CODE:add(name)
    add("deployment/paper-agent.service")
    for path in root.glob("*.md"):
        if path.name.lower().startswith(("notice","license","third_party","attribution")):add(path.name)
    for path in root.glob("*.ps1"):add(path.name)
    for name in ("papers.json","queries.json","qrels.json","manifest.json","openalex_snapshot.json","topics.json"):
        add("data/"+name)
    for name in ("catalog.json","per_query.csv","per_query.json","summary.json"):add("results/"+name)
    for name in CHECK_SOURCE:add("sources/"+name)
    def include_dir(name,extensions):
        for p in sorted((root/name).rglob("*")):
            if p.is_file() and not FORBIDDEN.intersection(p.relative_to(root).parts) and p.suffix in extensions:
                add(p.relative_to(root).as_posix(),p)
    for name in ("index.html", "style.css", "app.js"):
        add("web/" + name)
    include_dir("data/licenses",{".md",".txt"})
    include_dir("results/queries",{".json"})
    include_dir("results/walk",{".json"})
    include_dir("examples",{".json",".md"})
    include_dir("scripts",{".py"})
    add("integration/upstream_files.json")
    index=json.loads((root/"integration/upstream_files.json").read_text(encoding="utf-8"))
    for entry in index["files"]:
        name=PurePosixPath(entry["path"])
        if name.is_absolute() or ".." in name.parts or FORBIDDEN.intersection(name.parts):
            raise ValueError("Invalid integration layer member")
        path=root/"integration"/"upstream_changes"/name
        if sha(path.read_bytes())!=entry["sha256"]:
            raise ValueError("Changed integration file "+entry["path"])
        add("integration/upstream_changes/"+name.as_posix(),path)
    for path in (root/"integration").glob("*"):
        if path.is_file() and path.suffix in {".py",".md",".json",".ps1"}:
            add(path.relative_to(root).as_posix(),path)
    if any((root/"integration").glob("*.patch")):
        include_dir("integration",{".patch"})
    deliverables = deliverable_dir(root)
    validation = dict(VALIDATION)
    if deliverables.name == "课堂定稿":
        validation["slides_validation.json"] = "work/slides/classroom_validation.json"
    for name, source in validation.items():
        path = root / source
        add("validation/" + name, path if path.is_file() else root / "validation" / name)
    for ext in ("*.pptx","*.docx","*.md"):
        choices=[p for p in deliverables.glob(ext) if not p.name.startswith("~") and "草稿" not in p.name and "审阅" not in p.name]
        if len(choices)!=1:
            raise ValueError(f"Expected exactly one final {ext}: {choices}")
        add("deliverables/"+choices[0].name,choices[0])
        if ext == "*.pptx":
            check = json.loads(included["validation/slides_validation.json"].read_text(encoding="utf8"))
            if not check.get("passed") or check.get("deck_sha256") != sha(choices[0].read_bytes()):
                raise ValueError("Presentation validation does not match the selected deck.")
    for screenshot in sorted((deliverables / "演示截图").glob("*.png")):
        add("deliverables/演示截图/" + screenshot.name, screenshot)
    if not {"data/licenses/CSFCube-CC-BY-NC-4.0.md","scripts/audit.py","web/index.html","integration/test_workbench.py"}<=set(included):
        raise ValueError("Missing core files")
    check_native_walk(root, included)
    return dict(sorted(included.items()))


def check_native_walk(root, members):
    frontend = "integration/upstream_changes/front/src/"
    files = (
        "views/SessionWorkspaceView.vue", "components/session/CitationWalk.vue",
        "components/session/CitationWalkGraph.vue", "components/session/citationWalkModel.ts",
        "components/session/SessionTimeline.vue", "components/session/RuntimeEventTree.vue",
        "components/session/PaperReadingOrder.vue", "components/session/readingOrderExplanation.ts",
    )
    required = {frontend + name for name in files} | {"results/walk/fewrel.json", RDMA_SNAPSHOT}
    missing = sorted(required.difference(members))
    if missing or any(name.startswith("web/walk/") for name in members):
        raise ValueError(f"Invalid native walk bundle. Missing files: {missing}")
    vue_sources = [(root / path).read_text(encoding="utf-8") for path in members
                   if path.startswith(frontend) and path.endswith(".vue")]
    if any("<iframe" in source for source in vue_sources) or not any(
        re.search(r"<CitationWalk[\s/>]", source) for source in vue_sources
    ):
        raise ValueError("The session workspace must render the native citation walk component")
    evaluation = (root / "web/index.html").read_text(encoding="utf-8")
    if 'href="/sessions?walk=fewrel"' not in evaluation:
        raise ValueError("FewRel navigation does not point to the native session workspace")
    data = json.loads((root / "results/walk/fewrel.json").read_text(encoding="utf-8"))
    if data["status"] != "ready" or len(data["nodes"]) != 107 or not data["edges"]:
        raise ValueError("Incomplete frozen FewRel graph")
    rdma = json.loads((root / RDMA_SNAPSHOT).read_text(encoding="utf-8"))
    if (rdma["status"] != "ready" or len(rdma["nodes"]) != 21 or rdma["selected_count"] != 5
            or len(rdma["edges"]) != 14 or any(key in rdma for key in ("session", "turn_id", "run_id"))):
        raise ValueError("Incomplete or invalid RDMA demo snapshot")
    return {"frozen_candidates": len(data["nodes"]), "directed_edges": len(data["edges"]),
            "rdma_candidates": len(rdma["nodes"]), "rdma_route": "/sessions?walk=rdma",
            "workspace_route": "/sessions?walk=fewrel", "native_component": files[1]}


def build(root,destination):
    members=files(root)
    inventory={}
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in members.items():
            content=path.read_bytes()
            archive.writestr(name,content)
            inventory[name]={"sha256":sha(content),"bytes":len(content)}
        index={"files":inventory,"format":"PaperRank course submission v2"}
        archive.writestr("SUBMISSION_MANIFEST.json",json.dumps(index,ensure_ascii=False,indent=2))
    tmp.replace(destination)
    print(f"Built {destination} ({destination.stat().st_size:,} bytes, {len(members)+1} entries).",flush=True)
    return sha(destination.read_bytes())


def run(command,root,timeout=480):
    env={**os.environ,"PYTHONIOENCODING":"utf-8","PYTHONUTF8":"1"}
    result=subprocess.run(command,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          encoding="utf-8",errors="replace",timeout=timeout)
    if result.returncode:
        raise RuntimeError("Verification command failed: "+str(command)+"\n"+result.stdout[-4000:])
    return result.stdout


def hash_tree(folder):
    return {p.relative_to(folder).as_posix():sha(p.read_bytes()) for p in folder.rglob("*") if p.is_file()}


def browser_check(base, *, fewrel_demo=False):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as driver:
        executable=os.getenv("PAPER_RANK_BROWSER")
        if not executable and os.name=="nt":
            executable=next((str(p) for key in ("ProgramFiles(x86)","ProgramFiles","LOCALAPPDATA")
                             if os.getenv(key) for p in [Path(os.environ[key])/"Microsoft/Edge/Application/msedge.exe"] if p.is_file()),None)
        browser=driver.chromium.launch(executable_path=executable,headless=True)
        errors=[];external=[]
        try:
            page=browser.new_page()
            page.on("pageerror",lambda exc:errors.append(str(exc)))
            page.on("request",lambda req:external.append(req.url) if not req.url.startswith(base+"/") else None)
            page.goto(base+"/",wait_until="domcontentloaded")
            page.wait_for_selector("#rightList .paper")
            for method in ("source","bm25","text","fusion","direct","graph"):
                page.select_option("#right",method)
                assert page.locator("#rightList .paper").count()==5
            page.locator("#rightList .paper").first.click()
            assert page.locator("#evidence h3").is_visible()
            page.click("#evaluate")
            page.wait_for_selector("#metricBody table")
            assert page.locator("#metricBody tr").count()==7
            page.select_option("#metricSplit","dev")
            if fewrel_demo:
                page.goto(base+"/?q=53080736_method")
                page.wait_for_selector("#rightList .paper")
                assert page.locator("#query").input_value()=="53080736_method"
                assert page.locator("#poolSize").inner_text()=="107"
                for index, title, grade in ((0, "modeling relations", 2), (3, "prototypical networks", 0)):
                    page.locator("#rightList .paper").nth(index).click()
                    assert title in page.locator("#evidence h3").inner_text().lower()
                    assert f"人工相关性 {grade}/3" in page.locator("#evidence").inner_text()
                assert not page.locator("#walkDemo").is_visible()
            assert not errors and not external,(errors,external)
        finally:
            browser.close()
    return {"left_and_right_rankings":"rendered","method_controls":6,"evidence":"opened","metrics":"6 methods rendered","javascript_errors":errors,"remote_requests":external}


def http_smoke(root,check_browser):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1",0))
        port=probe.getsockname()[1]
    base=f"http://127.0.0.1:{port}"
    proc=subprocess.Popen([sys.executable,"-S","serve.py","--port",str(port)],cwd=root,
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for attempt in range(45):
            if proc.poll() is not None:
                raise RuntimeError("Offline HTTP process exited early")
            try:
                with urllib.request.urlopen(base+"/results/catalog.json",timeout=2) as r: catalog=json.load(r)
                break
            except OSError:
                if attempt==44:raise
                time.sleep(.15)
        for row in catalog["items"]:
            with urllib.request.urlopen(base+"/results/queries/"+row["id"]+".json",timeout=4) as r:
                data=json.load(r)
                assert data["id"]==row["id"] and len(data["ranks"])==6
        for path in ("index.html","app.js","style.css"):
            with urllib.request.urlopen(base+"/"+path,timeout=3) as r:assert r.status==200
        slides = json.loads((root / "validation/slides_validation.json").read_text(encoding="utf-8"))
        fewrel_demo = slides.get("classroom_case_id") == "53080736_method"
        return {"http_queries":len(catalog["items"]),"browser":browser_check(base, fewrel_demo=fewrel_demo) if check_browser else "not requested"}
    finally:
        proc.terminate()
        try:proc.wait(timeout=5)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()


def verify(archive, extracted, browser):
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        for name in names:
            item=PurePosixPath(name)
            if item.is_absolute() or ".." in item.parts or any(x in FORBIDDEN for x in item.parts):
                raise ValueError("Unsafe/unwanted member "+name)
        index=json.loads(z.read("SUBMISSION_MANIFEST.json"))["files"]
        assert len(names)==len(set(names)) and set(names)==set(index)|{"SUBMISSION_MANIFEST.json"} and z.testzip() is None
        z.extractall(extracted)
    for name,item in index.items():
        data=(extracted/name).read_bytes()
        assert sha(data)==item["sha256"] and len(data)==item["bytes"],name
    native_walk = check_native_walk(extracted, index)
    before = hash_tree(extracted / "results")
    # The classroom RDMA payload is a frozen live search snapshot, independent of the offline benchmark.
    del before[Path(RDMA_SNAPSHOT).relative_to("results").as_posix()]
    with tempfile.TemporaryDirectory(dir=extracted, prefix="recalculated-") as output:
        run([sys.executable, "-S", "run.py", "--out", output], extracted)
        assert hash_tree(Path(output)) == before, "Freshly generated results differ from submission"
        run([sys.executable, "-S", "scripts/audit.py", "--results", output,
             "--output", "validation/fresh-audit.json"], extracted)
    record=json.loads((extracted/"validation/fresh-audit.json").read_text(encoding="utf-8"))
    unit=run([sys.executable,"-S","-m","unittest","test_ranker"],extracted)
    assert record["passed"] and "\nOK" in unit
    smoke=http_smoke(extracted,browser)
    return {"archive_sha256":sha(archive.read_bytes()),"archive_bytes":archive.stat().st_size,
            "members":len(index)+1,"verified_member_sha256":len(index),"reproduced_results_byte_identical":len(before),
            "fresh_statistical_audit":"passed in independent Python -S process","unit_tests":unit.strip().splitlines()[-3:],
            "source_ranking_and_walk_combinations":record["checked_query_method_combinations"],
            "native_walk_bundle":native_walk,"offline_demo":smoke}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--verify-only",action="store_true")
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--verify",action="store_true")
    ap.add_argument("--browser",action="store_true",help="Also verify controls using optional Playwright and a local browser")
    ap.add_argument("--keep-extracted",type=Path,help="Store the tested copy for full Paper-Agent setup; must be new or empty")
    args=ap.parse_args()
    if args.dry_run:
        members=files(args.root);print(len(members),sum(p.stat().st_size for p in members.values()));return
    dest=(args.output or args.root/"deliverables"/"部署包"/NAME).resolve()
    if not args.verify_only:build(args.root,dest)
    if args.verify_only or args.verify:
        if args.keep_extracted:
            area=args.keep_extracted.resolve()
            area.mkdir(parents=True,exist_ok=True)
            if any(area.iterdir()):raise ValueError("Use a new or empty extraction directory.")
            report=verify(dest,area,args.browser)
        else:
            with tempfile.TemporaryDirectory(prefix="paper_rank_release_") as area:
                report=verify(dest,Path(area),args.browser)
        dest.with_suffix(".validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(report,ensure_ascii=False,indent=1))


if __name__=="__main__":
    main()
