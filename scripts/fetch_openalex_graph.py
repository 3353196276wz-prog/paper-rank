"""Resolve CSFCube paper identifiers to real OpenAlex reference lists.

Input is publication metadata only. Relevance, splits and candidate rankings are never read.
HTTP responses are cached; per-paper match decisions and the retrieval date are recorded.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SELECT = "id,doi,display_name,publication_year,referenced_works"


def canonical_title(title):
    return "".join(c for c in unicodedata.normalize("NFKD",title).casefold() if c.isalnum())


def doi_key(doi):
    return str(doi or "").lower().strip().removeprefix("https://doi.org/").removeprefix("http://dx.doi.org/")


def store_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def fetch(parameters, directory):
    query = urlencode({**parameters, "select":SELECT})
    key = hashlib.sha256(query.encode()).hexdigest()
    dest = directory / (key + ".json")
    if dest.is_file():
        return json.loads(dest.read_text(encoding="utf-8"))
    token = os.getenv("OPENALEX_API_KEY")
    url = "https://api.openalex.org/works?" + query
    if token:
        url += "&" + urlencode({"api_key":token})
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent":"PaperRank-course-literature-retrieval/1"}), timeout=35) as resp:
                data=json.load(resp)
            records=[{k:row.get(k) for k in SELECT.split(",")} for row in data["results"]]
            envelope={"retrieved_utc":datetime.now(timezone.utc).isoformat(), "query":query, "works":records}
            store_json(dest,envelope)
            return envelope
        except (HTTPError, URLError, TimeoutError) as exc:
            if isinstance(exc,HTTPError) and exc.code in (400,401,403,429):
                raise
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def candidates_for_doi(paper):
    choices=[]
    if paper.get("doi"):
        choices.append(doi_key(paper["doi"]))
    if paper.get("acl_id"):
        choices.append("10.18653/v1/" + str(paper["acl_id"]).lower())
    if paper.get("arxiv_id"):
        aid=re.sub(r"v\d+$", "", str(paper["arxiv_id"]).strip().lower().removeprefix("arxiv:"))
        choices.append("10.48550/arxiv." + aid)
    return list(dict.fromkeys(c for c in choices if c.startswith('10.') and '|' not in c))


def matched(doc, row, method, retrieved, query):
    if canonical_title(doc["title"]) != canonical_title(row["display_name"] or ""):
        return None
    if doc["year"] and row["publication_year"] and abs(doc["year"] - row["publication_year"])>3:
        return None
    if not row["id"] or not re.fullmatch(r"W\d+", row["id"].split("/")[-1]):
        return None
    refs=sorted({str(x).split("/")[-1] for x in row["referenced_works"] or [] if re.fullmatch(r"(?:https://openalex.org/)?W\d+",str(x))})
    return {"openalex_id":row["id"].split("/")[-1], "referenced_works":refs,
            "match_method":method, "openalex_title":row["display_name"], "openalex_year":row["publication_year"],
            "openalex_doi":doi_key(row["doi"]) or None, "retrieved_utc":retrieved, "request_sha256":hashlib.sha256(query.encode()).hexdigest()}


def gather(args):
    papers={p["id"]:p for p in json.loads(args.papers.read_text(encoding="utf-8"))}
    cache=args.http_cache
    cache.mkdir(parents=True,exist_ok=True)
    doi_docs=defaultdict(list)
    for pid,p in papers.items():
        for doi in candidates_for_doi(p):
            doi_docs[doi].append(pid)
    keys=sorted(doi_docs)
    envelopes=[]
    groups=[keys[n:n+args.batch_size] for n in range(0,len(keys),args.batch_size)]
    def doi_batch(group):
        return fetch({"filter":"doi:"+"|".join(group),"per_page":100},cache)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index,env in enumerate(pool.map(doi_batch,groups)):
            envelopes.append(env)
            if index%20==0:
                print(f"Identifier batches {index+1}/{len(groups)}",flush=True)
    matches={}
    for env in envelopes:
        for row in env["works"]:
            d=doi_key(row["doi"])
            for pid in doi_docs.get(d,[]):
                match=matched(papers[pid], row, "identifier_and_exact_title",env["retrieved_utc"],env["query"])
                if match and (pid not in matches or len(match["referenced_works"])>len(matches[pid]["referenced_works"])):
                    matches[pid]=match
    def checkpoint():
        payload={"source":"OpenAlex Works API","metadata_license":"CC0","retrieval_endpoint":"https://api.openalex.org/works",
                 "match_policy":"Published DOI, arXiv DataCite DOI or ACL DOI; require exact normalized title and year within 3. A title-only fallback requires one unique matching record. Among verified alternate IDs prefer the one with most resolved references.",
                 "counts_by_method":dict(Counter(m["match_method"] for m in matches.values())),
                 "papers_without_match":len(papers)-len(matches), "matches":dict(sorted(matches.items()))}
        store_json(args.output,payload)
        print(f"Resolved {len(matches)}/{len(papers)} papers; {sum(bool(x['referenced_works']) for x in matches.values())} with references",flush=True)
    checkpoint()
    if args.title_limit==0:
        return
    # Stable, metadata-only fallback sample; request budgets need not affect which papers get selected.
    remaining=sorted(set(papers)-set(matches),key=lambda p:hashlib.sha256(("csfcube-missing-title-v1:"+p).encode()).hexdigest())
    selected=remaining if args.title_limit<0 else remaining[:args.title_limit]
    def title_match(pid):
        p=papers[pid]
        title=p["title"].replace("|"," ").replace(","," ")
        # The search interface handles punctuation and proper nouns; accept exact matches only.
        env=fetch({"search":title,"per_page":5},cache)
        results=[m for w in env["works"] if (m:=matched(p,w,"unique_exact_title",env["retrieved_utc"],env["query"]))]
        return pid,results[0] if len(results)==1 else None
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index,(pid,result) in enumerate(pool.map(title_match,selected)):
                if result:
                    matches[pid]=result
                if (index+1)%75==0:
                    checkpoint()
    finally:
        checkpoint()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--papers",type=Path,default=ROOT/"data"/"papers.json")
    parser.add_argument("--output",type=Path,default=ROOT/"data"/"openalex_snapshot.json")
    parser.add_argument("--http-cache",type=Path,default=Path(tempfile.gettempdir())/"PaperRankSources"/"openalex")
    parser.add_argument("--batch-size",type=int,default=55)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--title-limit",type=int,default=0,help="Number of unresolved papers queried by title; 0 uses identifier-only queries.")
    gather(parser.parse_args())
