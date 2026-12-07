"""Rerank Paper-Agent search_results, or run its pinned OpenAlex connector for a new topic."""
import argparse
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ranker import openalex_id, rank
from run import decorate, save

REVISION="b0a04dda21d2c45218518512eaba8395852520ef"

def fetch_refs(works, dois):
    by_work, by_doi={},{}
    for field,values in (("openalex",sorted(works)),("doi",sorted(dois))):
        for start in range(0,len(values),30):
            params=urlencode({"filter":field+":"+"|".join(values[start:start+30]),"per_page":30,
                              "select":"id,doi,referenced_works"})
            with urlopen(Request("https://api.openalex.org/works?"+params,
                                 headers={"User-Agent":"PaperRank-Course/1.0"}),timeout=40) as response:
                for row in json.load(response)["results"]:
                    wid=openalex_id(row["id"]); refs=[openalex_id(x) for x in row.get("referenced_works") or []]
                    by_work[wid]=(wid,refs)
                    if row.get("doi"):by_doi[row["doi"].lower().removeprefix("https://doi.org/")]=(wid,refs)
    return by_work,by_doi

def convert(rows):
    docs=[];seen=set()
    for r in rows:
        identity=str(r.get("paperId") or r.get("id") or "").strip()
        title=str(r.get("title") or "").strip()
        if not identity or not title or identity in seen:continue
        seen.add(identity)
        wid=next((openalex_id(str(r.get(k))) for k in ("openalex_id","id","url","paperId")
                  if re.fullmatch(r"(?:https?://openalex\.org/)?W[0-9]+",str(r.get(k,"")),re.I)),"")
        doi=str(r.get("doi") or "").strip().lower().removeprefix("https://doi.org/")
        if not doi and identity.lower().startswith("10."):doi=identity.lower()
        docs.append({"id":identity,"title":title,"abstract":r.get("abstract") or "","year":r.get("year") or None,
                     "doi":doi,"openalex_id":wid,"url":r.get("url") or ("https://doi.org/"+doi if doi else ""),
                     "referenced_works":[openalex_id(x) for x in r.get("referenced_works",[])]})
    if not docs:raise ValueError("No papers with an identifier and title in the upstream result.")
    return docs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--topic",required=True)
    a=p.add_mutually_exclusive_group(required=True)
    a.add_argument("--input",type=Path,help="JSON list or Paper-Agent state with search_results")
    a.add_argument("--checkout",type=Path,help="Upstream checkout. Runs its actual OpenAlex connector (requires httpx).")
    p.add_argument("--limit",type=int,default=40);p.add_argument("--offline",action="store_true")
    p.add_argument("--output",required=True,type=Path)
    args=p.parse_args()
    if args.output.resolve().is_relative_to(Path(__file__).resolve().parent/'results'):
        p.error("Use a separate output path so benchmark results can be reproduced.")
    if not 1<=args.limit<=200:p.error("--limit must be between 1 and 200")
    if args.checkout:
        if args.offline:p.error("Use --input with --offline.")
        sys.path.insert(0,str(args.checkout.resolve()))
        from src.paper_retrieval.connectors.openalex import OpenAlexPaperConnector
        from src.paper_retrieval.models import SearchRequest
        connector=OpenAlexPaperConnector()
        try: rows=[paper.to_dict() for paper in connector.search(SearchRequest(query=args.topic,limit=args.limit))]
        finally:connector.client.close()
    else:
        payload=json.loads(args.input.read_text(encoding="utf-8-sig"))
        rows=payload if isinstance(payload,list) else payload["search_results"]
    docs=convert(rows)
    if not args.offline:
        works={d["openalex_id"] for d in docs if d["openalex_id"] and not d["referenced_works"]}
        dois={d["doi"] for d in docs if d["doi"] and not d["openalex_id"] and not d["referenced_works"]}
        by_work,by_doi=fetch_refs(works,dois)
        for d in docs:
            hit=by_work.get(d["openalex_id"]) or by_doi.get(d["doi"])
            if hit:d["openalex_id"],d["referenced_works"]=hit
    q={"id":"imported","label":args.topic,"text":args.topic,"split":"demo"}
    result=decorate(q,docs,rank(args.topic,docs),{})
    result["origin"]="Paper-Agent OpenAlex connector" if args.checkout else "Imported list in supplied order"
    result["source_input"]={"topic":args.topic,"search_results":docs}
    save(args.output,result)
    print(f"Ranked {len(docs)} papers; {result['pairs']} linked pairs. Saved {args.output}")
if __name__=="__main__":main()
