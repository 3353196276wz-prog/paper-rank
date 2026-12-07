"""Rank frozen candidate pools; keep judgments out of all ranking inputs."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from ranker import METHODS, GRAPH_SHARE, blend, positions, rank, walk_payload

ROOT = Path(__file__).resolve().parent
RELEVANT = 2
def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    f=path.with_suffix(".tmp")
    f.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf-8")
    f.replace(path)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def metrics(ranking,grades):
    def dcg(values):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(values[:5]))
    ordered=[grades[i] for i in ranking[:5]]
    ideal=dcg(sorted(grades,reverse=True))
    hits=sum(g>=RELEVANT for g in ordered)
    return {"ndcg5":dcg(ordered)/ideal if ideal else 0., "p5":hits/5, "hits5":hits}
def aggregate(rows):
    return {m:{k:statistics.mean(r[m][k] for r in rows) for k in ("ndcg5","p5","hits5")} for m in METHODS}
def interval(rows):
    groups={}
    for r in rows:
        groups.setdefault(r["seed_id"],[]).append(r["graph"]["ndcg5"]-r["fusion"]["ndcg5"])
    rng=random.Random(2026)
    vals=[]
    for _ in range(5000):
        sample=[v for group in rng.choices(list(groups.values()),k=len(groups)) for v in group]
        vals.append(statistics.mean(sample))
    vals.sort()
    return [vals[124],vals[4874]]
def decorate(q,docs,res,judgments):
    ranks=res["ranks"]
    graph=res["details"]["graph"]
    rows=[]
    for i,d in enumerate(docs):
        links=[]
        for e in graph["incoming"][i][:3]:
            source=docs[e["from"]]
            examples = sorted(set(source.get("referenced_works", [])) & set(d.get("referenced_works", [])))[:3] if e["shared"] else []
            links.append({"id":source["id"],"title":source["title"],
                          "direct":e["direct"],"shared":e["shared"],"example_refs":examples,"flow":round(e["flow"],7)})
        rows.append({"id":d["id"],"title":d["title"],"year":d.get("year"),
                     "url":d.get("url") or d.get("doi") or ("https://openalex.org/"+d["openalex_id"] if d.get("openalex_id") else ""),
                     "excerpt":(d.get("abstract") or "")[:1200],"grade":judgments.get(d["id"]),
                     "references":len(d.get("referenced_works",[])), "seed":round(res["seed"][i],7),
                     "stationary":round(graph["pi"][i],7),"edges":links,"connected":i in graph["connected"]})
    return {"id":q["id"],"label":q.get("label") or q.get("query_title") or q.get("title") or q.get("seed_title") or q["text"][:90],
            "text":q["text"],"facet":q.get("facet",""),"split":q["split"],"papers":rows,
            "ranks":ranks,"pairs":graph["unique_pairs"],"source_url":q.get("source_url","")}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--topics-only",action="store_true")
    args=parser.parse_args()
    data,out=args.data,args.out
    catalog=[]
    if not args.topics_only:
        papers={str(d["id"]):d for d in load(data/"papers.json")}
        queries=load(data/"queries.json")
        qrels=load(data/"qrels.json")
    else:
        papers,queries,qrels={},[],{}
    seed_sets={s:set() for s in ("dev","test")}
    records=[]
    sensitivity={k:[] for k in (0.,.15,.35,.60,1.)}
    for q in queries:
        qid=str(q["id"]); split=q["split"]
        docs=[papers[str(k)] for k in q["candidate_ids"]]
        if len(docs)<5:raise ValueError(qid+" has fewer than five candidates")
        res=rank(q["text"],docs)
        if qid == "53080736_method":
            walk = walk_payload(q["text"], docs, 5)
            walk["label"] = "FewRel · 少样本关系分类"
            save(out / "walk" / "fewrel.json", walk)
        labels=qrels[qid]
        if set(labels)!=set(q["candidate_ids"]):raise ValueError("Incomplete judgments "+qid)
        grades=[int(labels[str(d["id"])]) for d in docs]
        if not all(g in range(4) for g in grades):raise ValueError("Unexpected relevance scale")
        seed=str(q.get("seed_id") or q.get("query_seed_id") or q.get("seed_paper_id") or qid)
        seed_sets[split].add(seed)
        g=res["details"]["graph"]
        row={"id":qid,"seed_id":seed,"split":split,"facet":q.get("facet",""),
             "count":len(docs),"judged_positive":sum(v>=RELEVANT for v in grades),"zero_ideal":not any(grades),
             "connected":len(g["connected"]),"direct_pairs":res["details"]["direct"]["unique_pairs"],
             "all_pairs":g["unique_pairs"],"has_refs":sum(bool(d.get("referenced_works")) for d in docs)}
        for method,ranked in res["ranks"].items():
            row[method]=metrics(ranked,grades)
        if split=="dev":
            for share,measures in sensitivity.items():
                ranked=blend(res["seed"],g["pi"],set(g["connected"]),res["ranks"]["fusion"],share)
                measures.append(metrics(ranked,grades)["ndcg5"])
        # New-paper exposure is a descriptive diagnostic (year relative to pool median).
        fy=[d["year"] for d in docs if isinstance(d.get("year"),int)]
        if fy:
            cutoff=statistics.median(fy)
            row["year_median"]=cutoff
            for m in ("fusion","graph"):
                row["newer_in_five_"+m]=sum(docs[i].get("year") is not None and docs[i]["year"]>=cutoff
                                              for i in res["ranks"][m][:5])
        row["ndcg_delta"]=row["graph"]["ndcg5"]-row["fusion"]["ndcg5"]
        row["top5_changed"]=res["ranks"]["graph"][:5]!=res["ranks"]["fusion"][:5]
        records.append(row)
        item=decorate(q,docs,res,labels)
        item["scores"]={m:row[m] for m in METHODS}
        save(out/"queries"/(qid+".json"),item)
        catalog.append({k:item[k] for k in ("id","label","split","facet")})
    if seed_sets["dev"] & seed_sets["test"]:raise ValueError("Seed leakage between development and test")
    for q in load(data/"topics.json"):
        docs=q["papers"]; res=rank(q["text"],docs)
        item=decorate(q,docs,res,{})
        save(out/"queries"/(q["id"]+".json"),item)
        catalog.append({k:item[k] for k in ("id","label","split","facet")})
    if args.topics_only:
        save(out/"catalog.json",{"items":catalog,"methods":METHODS})
        return
    summary={"methods":METHODS,"high_relevance_min":RELEVANT,"graph_share":GRAPH_SHARE,
             "input_sha256":{name:digest(data/name) for name in ("papers.json","queries.json","qrels.json","topics.json")},
             "sensitivity_dev":{str(k):statistics.mean(v) for k,v in sensitivity.items()},
             "splits":{}}
    for s in ("dev","test"):
        subset=[r for r in records if r["split"]==s]
        summary["splits"][s]={"queries":len(subset),"seeds":len(seed_sets[s]),"scores":aggregate(subset),
                     "ci_graph_minus_fusion":interval(subset),"win_tie_loss":[sum(r["ndcg_delta"]>1e-10 for r in subset),
                     sum(abs(r["ndcg_delta"])<=1e-10 for r in subset),sum(r["ndcg_delta"]< -1e-10 for r in subset)],
                     "top5_changed":sum(r["top5_changed"] for r in subset),
                     "cases":{k:fn(subset,key=lambda r:r["ndcg_delta"])["id"] for k,fn in [("best",max),("worst",min)]},
                     "totals":{k:sum(r[k] for r in subset) for k in ("count","has_refs","connected","direct_pairs","all_pairs","zero_ideal")},
                     "facet_scores":{f:aggregate([r for r in subset if r["facet"]==f]) for f in sorted({r["facet"] for r in subset})}}
        yrs=[r for r in subset if "year_median" in r]
        if yrs:
            summary["splits"][s]["newer_top5"]={m:statistics.mean(r["newer_in_five_"+m] for r in yrs) for m in ("fusion","graph")}
    save(out/"summary.json",summary); save(out/"per_query.json",records)
    with (out/"per_query.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["query","seed","split","facet","method","ndcg@5","P@5","high_relevance_in_top5","candidates","connected"])
        for r in records:
            for m in METHODS:w.writerow([r["id"],r["seed_id"],r["split"],r["facet"],m,*[r[m][k] for k in ("ndcg5","p5","hits5")],r["count"],r["connected"]])
    save(out/"catalog.json",{"items":catalog,"methods":METHODS})
    for s,vals in summary["splits"].items():
        print(s,vals["queries"],{m:round(v["ndcg5"],4) for m,v in vals["scores"].items()})
if __name__=="__main__":main()
