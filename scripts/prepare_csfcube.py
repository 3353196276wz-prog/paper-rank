"""Build the released CSFCube pool with bibliographic fields and separate human qrels.

No relevance judgements take part in the split, the query text or candidate ordering.
Optional --citation-cache loads the separately downloaded, title-checked OpenAlex matches.
The author-released SPECTER scores are distances, with smaller distances ranked first.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
REVISION = "7ffe012c1d92c470f185fc086086caf5b8e05ef3"
BASE = f"https://raw.githubusercontent.com/iesl/CSFCube/{REVISION}"
FACETS = ("background", "method", "result")
DATA_SEED = "paper-rank-csfcube-seed-v1"


def export_json(path, value):
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sources():
    paths = ["LICENSE.md", "datasheet.md", "queries-release.csv", "evaluation_splits.json",
             "abstracts-csfcube-preds.jsonl", "README.md"]
    for facet in FACETS:
        paths.append(f"test-pid2anns-csfcube-{facet}.json")
        paths.append(f"eval_scripts/sample_ranked_pools/test-pid2pool-csfcube-specter-{facet}-ranked.json")
    return paths


def fetch(directory, name):
    dest = directory / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        request = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "paper-rank-course/1"})
        with urllib.request.urlopen(request, timeout=90) as response:
            data = response.read()
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)
    return {"path": name, "sha256": sha256(dest.read_bytes()).hexdigest()}


def run(args):
    cache = args.source_cache
    cache.mkdir(parents=True, exist_ok=True)
    destination = args.destination
    destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        source_files = list(pool.map(lambda name: fetch(cache, name), sources()))
    docs = {}
    raw_abstracts = {}
    with (cache / "abstracts-csfcube-preds.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            pid, meta = str(raw["paper_id"]), raw["metadata"]
            if pid in docs:
                raise ValueError(f"Duplicate document {pid}")
            raw_abstracts[pid] = raw
            doi = (meta.get("doi") or "").strip().lower().removeprefix("https://doi.org/")
            docs[pid] = {"id": pid, "title": raw["title"], "abstract": " ".join(raw["abstract"]),
                         "year": int(meta["year"]) if str(meta.get("year", "")).isdigit() else None,
                         "doi": doi or None, "arxiv_id": meta.get("arxiv_id"), "acl_id": meta.get("acl_id"),
                         "url": f"https://doi.org/{doi}" if doi else f"https://api.semanticscholar.org/CorpusID:{pid}",
                         "openalex_id": None, "referenced_works": [], "reference_source": "unmatched"}
    with (cache / "queries-release.csv").open(encoding="utf-8-sig", newline="") as handle:
        query_info = {(r["pid"], r["facet"]) for r in csv.DictReader(handle)}
    seeds = {q[0] for q in query_info}
    seed_order = sorted(seeds, key=lambda x: sha256(f"{DATA_SEED}:{x}".encode()).hexdigest())
    dev_seeds = set(seed_order[:len(seed_order)//2])
    queries, qrels, removed = [], {}, []
    for facet in FACETS:
        annotations = load(cache / f"test-pid2anns-csfcube-{facet}.json")
        distances = load(cache / f"eval_scripts/sample_ranked_pools/test-pid2pool-csfcube-specter-{facet}-ranked.json")
        assert set(annotations) == set(distances)
        for pid, ann in sorted(annotations.items()):
            qid = f"{pid}_{facet}"
            assert (pid, facet) in query_info
            candidates = list(map(str, ann["cands"]))
            grades = ann["relevance_adju"]
            assert len(candidates) == len(set(candidates)) == len(grades)
            judged = {cid: int(g) for cid, g in zip(candidates, grades)}
            if pid in judged:
                removed.append(qid)
                del judged[pid]
            ordered = [(str(cid), float(dist)) for cid, dist in distances[pid] if str(cid) != pid]
            assert len(ordered) == len(judged) and set(judged) == {x[0] for x in ordered}
            assert len(ordered) > 0 and all(ordered[i][1] <= ordered[i+1][1] for i in range(len(ordered)-1))
            assert set(judged.values()) <= {0, 1, 2, 3}
            row = raw_abstracts[pid]
            # Objectives belong to the background/problem facet in this three-facet retrieval setup.
            tags = {"background_label", "objective_label"} if facet == "background" else {f"{facet}_label"}
            facet_texts = [sent for sent, tag in zip(row["abstract"], row["pred_labels"]) if tag in tags]
            if not facet_texts:
                raise ValueError(f"No facet sentence for {qid}")
            queries.append({"id": qid, "query_seed_id": pid, "facet": facet,
                            "text": " ".join(facet_texts), "query_title": docs[pid]["title"],
                            "split": "dev" if pid in dev_seeds else "test",
                            "candidate_ids": [x[0] for x in ordered],
                            "specter_distances": [x[1] for x in ordered], "original_order": "CSFCube released SPECTER (ascending distance)"})
            qrels[qid] = judged
    assert len(queries) == len(query_info)
    if args.citation_cache and args.citation_cache.is_file():
        enriched = load(args.citation_cache)
        for pid, match in enriched["matches"].items():
            doc = docs[pid]
            doc["openalex_id"] = match["openalex_id"]
            doc["referenced_works"] = match["referenced_works"]
            doc["reference_source"] = "openalex/" + match["match_method"]
            if not doc["doi"]:
                doc["url"] = "https://openalex.org/" + match["openalex_id"]
    papers_file, queries_file, qrels_file = [destination / name for name in ("papers.json","queries.json","qrels.json")]
    export_json(papers_file, list(docs.values()))
    export_json(queries_file, queries)
    export_json(qrels_file, qrels)
    licenses = destination / "licenses"
    licenses.mkdir(exist_ok=True)
    shutil.copyfile(cache / "LICENSE.md", licenses / "CSFCube-CC-BY-NC-4.0.md")
    manifest = {
        "name": "CSFCube faceted research-paper retrieval, fixed judged candidate reranking",
        "project": "https://github.com/iesl/CSFCube", "source_revision": REVISION, "source_files": source_files,
        "citation": "Mysore, O'Gorman, McCallum & Zamani (2021), CSFCube – A Test Collection of Computer Science Research Articles for Faceted Query by Example, NeurIPS Datasets and Benchmarks.",
        "license": "CC BY-NC 4.0 for CSFCube; OpenAlex CC0 metadata",
        "split": {"unit":"seed paper id", "algorithm":"ascending SHA256(salt + ':' + seed_id), first half dev", "salt":DATA_SEED,
                  "note":"Custom seed-disjoint split. Official all/fold1 overlaps on seven seed IDs across facets.",
                  "dev_seeds":sorted(dev_seeds), "test_seeds":sorted(seeds-dev_seeds),
                  "query_counts":dict(Counter(q["split"] for q in queries))},
        "query_text":"Only seed abstract sentences carrying the released matching predicted facet label; background includes objective. No candidate labels or candidate text are used to form the query.",
        "candidate_order":"Official saved SPECTER distances in ascending order. All unique non-self candidates are retained; pool origin is CSFCube, not Paper-Agent/source ranking.",
        "self_query_candidates_removed":removed, "paper_count":len(docs), "seed_count":len(seeds), "query_count":len(queries),
        "candidate_pairs":sum(map(len,qrels.values())), "facet_counts":dict(Counter(q["facet"] for q in queries)),
        "graded_judgements":"Adjudicated integer labels from relevance_adju (0, 1, 2, 3); evaluation only.",
        "openalex_matches":sum(bool(x["openalex_id"]) for x in docs.values()),
        "papers_with_references":sum(bool(x["referenced_works"]) for x in docs.values()),
        "reference_id_count":sum(len(x["referenced_works"]) for x in docs.values()),
        "output_sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in (papers_file,queries_file,qrels_file)}}
    if args.citation_cache and args.citation_cache.is_file():
        manifest["openalex_snapshot"] = {k:v for k,v in enriched.items() if k!="matches"}
    export_json(destination / "manifest.json", manifest)
    print({k:manifest[k] for k in ("paper_count","seed_count","query_count","candidate_pairs","openalex_matches","papers_with_references")})
    print("queries by split",manifest["split"]["query_counts"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache",type=Path,default=Path(tempfile.gettempdir()) / "PaperRankSources" / REVISION)
    parser.add_argument("--destination",type=Path,default=ROOT / "data")
    parser.add_argument("--citation-cache",type=Path,default=ROOT / "data" / "openalex_snapshot.json")
    run(parser.parse_args())
