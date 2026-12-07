"""Freeze six OpenAlex search responses for the classroom, independently of judged evaluation."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
TOPICS = [
    ("diarization", "会议录音中的说话人分段", "speaker diarization meetings"),
    ("paper-rec", "用引用图推荐论文", "citation graph research paper recommendation"),
    ("graph-summarization", "图上的文本摘要", "graph based extractive text summarization"),
    ("retrieval", "稠密检索与开放域问答", "dense passage retrieval open domain question answering"),
    ("explanation", "推荐系统如何解释结果", "explainable recommender systems"),
    ("entity-link", "图上的实体消歧", "graph based entity disambiguation"),
]
SELECT = "id,doi,display_name,publication_year,referenced_works,abstract_inverted_index,primary_location"
def fetch(topic):
    slug, title, query = topic
    params = urllib.parse.urlencode({"search": query, "per_page": 40, "select": SELECT})
    url = "https://api.openalex.org/works?" + params
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent":"PaperRank-NLP-Course/1.0"})
            with urllib.request.urlopen(req, timeout=45) as response:
                raw = response.read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    docs = []
    for item in json.loads(raw)["results"]:
        inv = item.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, positions in inv.items() for pos in positions)
        if not item.get("id") or not item.get("display_name"):
            continue
        wid = item["id"].rsplit("/", 1)[-1]
        docs.append({"id": wid, "title": item["display_name"], "openalex_id": wid,
                     "year": item.get("publication_year"), "doi": item.get("doi"),
                     "url": item.get("doi") or item["id"],
                     "abstract": " ".join(w for _, w in words),
                     "referenced_works": [w.rsplit("/", 1)[-1] for w in item.get("referenced_works") or []]})
    if len(docs) < 10:
        raise ValueError(f"{slug} returned fewer than ten papers")
    return {"id": slug,"label":title,"text":query,"split":"demo","source_url":url,
            "fetched_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "response_sha256":hashlib.sha256(raw).hexdigest(), "papers":docs,
            "candidate_ids":[d["id"] for d in docs]}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=ROOT/"data"/"topics.json")
    args=ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        topics=list(pool.map(fetch,TOPICS))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(topics,ensure_ascii=False,indent=1),encoding="utf-8")
    tmp.replace(args.output)
    for t in topics:print(t["id"],len(t["papers"]),sum(bool(p["referenced_works"]) for p in t["papers"]))
if __name__=="__main__":
    main()
