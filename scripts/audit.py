"""Independently verify frozen inputs, expert judgements, metrics and citation walks.

This program uses the Python standard library and never imports the ranking system.
NumPy, when present, also independently solves the PageRank linear equations.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import unicodedata
import zipfile


ROOT = Path(__file__).resolve().parents[1]
GOLD_REVISION = "7ffe012c1d92c470f185fc086086caf5b8e05ef3"
METHODS = ("source","bm25","text","fusion","direct","graph")
TOL = 1.e-11


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(condition, issue):
    if not condition:
        raise AssertionError(issue)


def close(x,y,issue,tol=TOL):
    check(abs(x-y)<=tol, f"{issue}: {x} != {y}")


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def titlekey(s):
    return "".join(ch for ch in unicodedata.normalize("NFKD",s.casefold()) if ch.isalnum())


def oid(s):
    return (s or "").strip().rsplit("/",1)[-1].upper()


def assess(order, grades):
    ideal = sum(((1 << v)-1)/math.log2(r+1) for r,v in enumerate(sorted(grades.values(), reverse=True)[:5],1))
    observed = [grades[x] for x in order[:5]]
    hit = len([g for g in observed if g in (2,3)])
    dcg = sum(((1 << v)-1)/math.log2(r+1) for r,v in enumerate(observed,1))
    return {"ndcg5":dcg/ideal if ideal else 0., "p5":hit/5, "hits5":hit}


def inspect_sources(root,data,manifest,queries,qrels,papers):
    path = root/"sources"/"CSFCube-pinned-source.zip"
    check(manifest["source_revision"]==GOLD_REVISION,"wrong CSFCube revision")
    report={}
    with zipfile.ZipFile(path) as pack:
        for item in manifest["source_files"]:
            check(hash_bytes(pack.read(item["path"])) == item["sha256"],item["path"])
        check(pack.read("LICENSE.md")== (data/"licenses/CSFCube-CC-BY-NC-4.0.md").read_bytes(),"license changed")
        original={r["paper_id"]:r for line in pack.read("abstracts-csfcube-preds.jsonl").splitlines() if (r:=json.loads(line))}
        check(set(original)==set(papers),"source corpus paper IDs")
        for doc,p in papers.items():
            check(p["abstract"]==" ".join(original[doc]["abstract"]) and p["title"]==original[doc]["title"],"paper text "+doc)
        raw_pairs=0; withheld_self=0
        seeds_by_group=defaultdict(set)
        specter_scores={}
        for facet in ("background","method","result"):
            raw=json.loads(pack.read(f"test-pid2anns-csfcube-{facet}.json"))
            spectral=json.loads(pack.read(f"eval_scripts/sample_ranked_pools/test-pid2pool-csfcube-specter-{facet}-ranked.json"))
            for seed,judgements in raw.items():
                key=f"{seed}_{facet}"; q=queries[key]
                check(key in qrels and q["query_seed_id"]==seed and q["facet"]==facet,key)
                pool={cid:int(r) for cid,r in zip(judgements["cands"],judgements["relevance_adju"])}
                raw_pairs+=len(pool)
                if seed in pool:
                    del pool[seed];withheld_self+=1
                check(qrels[key]==pool and set(pool)==set(q["candidate_ids"]),key+" human labels/pool")
                ranked=[(str(x),float(v)) for x,v in spectral[seed] if str(x)!=seed]
                check(ranked==sorted(ranked,key=lambda pair:pair[1]),key+" descending distance?")
                check([x for x,_ in ranked]==q["candidate_ids"] and [v for _,v in ranked]==q["specter_distances"],key+" external order")
                doc=original[seed]
                tags={"background_label","objective_label"} if facet=="background" else {facet+"_label"}
                txt=" ".join(t for t,l in zip(doc["abstract"],doc["pred_labels"]) if l in tags)
                check(q["text"]==txt and txt,key+" query text")
                specter_scores[key]=assess([x for x,_ in ranked],pool)
                seeds_by_group[q["split"]].add(seed)
        check(not seeds_by_group["dev"] & seeds_by_group["test"],"split leakage")
        check(set(specter_scores)==set(queries)==set(qrels),"query ID sets")
        salt=manifest["split"]["salt"];full=seeds_by_group["dev"]|seeds_by_group["test"]
        sorted_seeds=sorted(full,key=lambda s:hash_bytes((salt+":"+s).encode()))
        check(seeds_by_group["dev"]==set(sorted_seeds[:len(full)//2]),"split assignment")
        report.update(source_revision=GOLD_REVISION,verified_source_files=len(manifest["source_files"]),
                      raw_pairs=raw_pairs,self_matches_excluded=withheld_self,retained_pairs=raw_pairs-withheld_self,
                      query_text_reproduced=len(specter_scores), disjoint_seed_counts={k:len(v) for k,v in seeds_by_group.items()},
                      doc_count=len(original), official_distances_and_adjudications="exact")
    return report,specter_scores


def inspect_reference_snapshot(root,data,papers):
    snapshot=load(data/"openalex_snapshot.json")["matches"]
    raw_by_request={}
    with zipfile.ZipFile(root/"sources"/"OpenAlex-reference-responses.zip") as pack:
        for filename in pack.namelist():
            content=json.loads(pack.read(filename))
            digest=hash_bytes(content["query"].encode())
            check(filename==f"{digest}.json","OpenAlex request provenance")
            raw_by_request[digest] = {oid(w["id"]):w for w in content["works"]}
    known=set()
    for pid,p in papers.items():
        m=snapshot.get(pid)
        if not m:
            check(not p["referenced_works"] and p["openalex_id"] is None,"unmatched unexpectedly has graph data "+pid)
            continue
        check(oid(m["openalex_id"])==p["openalex_id"] and re.fullmatch(r"W\d+",p["openalex_id"]),pid+" metadata ID")
        check(m["referenced_works"]==p["referenced_works"] and len(m["referenced_works"])==len(set(m["referenced_works"])),pid+" refs")
        check(titlekey(m["openalex_title"])==titlekey(p["title"]),pid+" title")
        if p["year"] is not None and m["openalex_year"] is not None:
            check(abs(p["year"]-m["openalex_year"])<=3,pid+" publication year")
        check(all(re.fullmatch(r"W\d+",v) for v in m["referenced_works"]),pid+" reference ID")
        work=raw_by_request[m["request_sha256"]][p["openalex_id"]]
        check(work["display_name"]==m["openalex_title"] and work["publication_year"]==m["openalex_year"],pid+" original API record")
        check({oid(x) for x in work["referenced_works"] or []}==set(m["referenced_works"]),pid+" original API outgoing direction")
        known.update(m["referenced_works"])
    check(len(snapshot)==sum(bool(p["openalex_id"]) for p in papers.values()),"unconsumed OpenAlex match")
    return {"verified_api_batches":len(raw_by_request),"matched":len(snapshot),"with_references":sum(bool(p["referenced_works"]) for p in papers.values()),
            "reference_records":sum(len(m["referenced_works"]) for m in snapshot.values()),"unique_references":len(known)}


def reference_matrix(docs,shared):
    targets=[oid(p.get("openalex_id")) for p in docs]
    ref=[set(oid(x) for x in p["referenced_works"]) for p in docs]
    edges=[{} for _ in docs]
    by_id=defaultdict(list);cited_in=defaultdict(list)
    for i,(key,refs) in enumerate(zip(targets,ref)):
        if key:by_id[key].append(i)
        for refid in refs:cited_in[refid].append(i)
    # Build outgoing i->j edges by joining references against candidate identifiers.
    for i,refs in enumerate(ref):
        for reference in refs:
            for j in by_id.get(reference,()):
                if i!=j: edges[i][j]=1.
    if shared:
        pair_counts=Counter()
        for citing in cited_in.values():
            for pos,i in enumerate(citing):
                for j in citing[:pos]:
                    pair_counts[j,i]+=1
        for (i,j),n in pair_counts.items():
            if n>=2:
                w=n/math.sqrt(len(ref[i])*len(ref[j]))
                edges[i][j]=edges[i].get(j,0)+w;edges[j][i]=edges[j].get(i,0)+w
    return edges


def independent_walk(seed,edges,dense):
    n=len(seed)
    if dense:
        import numpy as np
        A=np.empty((n,n),dtype=float)
        for i,row in enumerate(edges):
            if row:
                A[i,:]=0
                for j,w in row.items():A[i,j]=w/sum(row.values())
            else: A[i,:]=seed
        pi=np.linalg.solve(np.eye(n)-.75*A.T,.25*np.asarray(seed))
        return pi.tolist()
    # Normalized probability pushes with explicit restart contributions. This code never
    # calls ranker.walk or reuses either its adjacency or its probability vectors.
    probs=list(seed)
    trans=[{j:v/sum(row.values()) for j,v in row.items()} for row in edges]
    for _ in range(600):
        nxt=[.25*s for s in seed]
        for i,row in enumerate(trans):
            if row:
                for j,p in row.items():nxt[j]+=.75*probs[i]*p
            else:
                w=.75*probs[i]
                for j,s in enumerate(seed):nxt[j]+=w*s
        diff=sum(abs(a-b) for a,b in zip(nxt,probs));probs=nxt
        if diff<1e-13: return probs
    raise RuntimeError("Audit solver failed to converge")


def validate_walk(qid,docs,out,share,dense):
    n=len(docs); ranks=out["ranks"]
    text_pos={node:i+1 for i,node in enumerate(ranks["text"])}
    raw=[1/(11+i)+1/(10+text_pos[i]) for i in range(n)]
    seed=[v/sum(raw) for v in raw]
    maxdiff=max(abs(r["seed"]-s) for r,s in zip(out["papers"],seed))
    base=sorted(range(n),key=lambda i:(-seed[i],i))
    check(base==ranks["fusion"],qid+" RRF order")
    for name in ("direct","graph"):
        edges=reference_matrix(docs,name=="graph")
        stationary=independent_walk(seed,edges,dense)
        close(1.,sum(stationary),qid+" stationary sum")
        check(min(stationary)>=0,qid+" negative stationary probability")
        participants={i for i,row in enumerate(edges) if row}|{j for row in edges for j in row}
        blends=[(1-share)*s+share*p for s,p in zip(seed,stationary)]
        eligible=[i for i in base if i in participants]
        perm=iter(sorted(eligible,key=lambda i:-blends[i]))
        proposal=[next(perm) if i in participants else i for i in base]
        # Stationary floating-point ties may swap equally scored nodes.
        if proposal!=ranks[name]:
            for i,j in zip(proposal,ranks[name]):
                close(blends[i],blends[j],qid+" walk ranking "+name,1e-9)
                check((i in participants)==(j in participants),qid+" unsupported reorder")
        if name=="graph":
            maxdiff=max(maxdiff,max(abs(r["stationary"]-p) for r,p in zip(out["papers"],stationary)))
            check(len({tuple(sorted((i,j))) for i,row in enumerate(edges) for j in row})==out["pairs"],qid+" graph pairs")
            for i,rec in enumerate(out["papers"]):
                check(bool(rec["connected"])==(i in participants),qid+" connected bit")
                for edge in rec["edges"]:
                    j=next(k for k,p in enumerate(docs) if p["id"]==edge["id"])
                    direct=bool(oid(docs[i].get("openalex_id")) in {oid(x) for x in docs[j]["referenced_works"]})
                    check(bool(edge["direct"])==direct and i in edges[j],qid+" direction of citation")
                    intersection={oid(x) for x in docs[i]["referenced_works"]}&{oid(x) for x in docs[j]["referenced_works"]}
                    check(edge["shared"]==(len(intersection) if len(intersection)>=2 else 0),qid+" shared references")
                    close(edge["flow"],.75*stationary[j]*edges[j][i]/sum(edges[j].values()),qid+" incoming flow",6.e-8)
    check(maxdiff<6e-8,qid+" 7-decimal exported probabilities")
    return maxdiff


def audit(root,data,out):
    summary=load(out/"summary.json");manifest=load(data/"manifest.json")
    for hashes in [manifest["output_sha256"],summary["input_sha256"]]:
        for filename,digest in hashes.items():check(hash_bytes((data/filename).read_bytes())==digest, filename+" frozen digest")
    docs={p["id"]:p for p in load(data/"papers.json")}
    queries={q["id"]:q for q in load(data/"queries.json")}
    labels=load(data/"qrels.json")
    source_report,official_source=inspect_sources(root,data,manifest,queries,labels,docs)
    reference_report=inspect_reference_snapshot(root,data,docs)
    per={r["id"]:r for r in load(out/"per_query.json")}
    check(set(queries)==set(per),"per_query rows")
    csv_by_key={(r["query"],r["method"]):r for r in csv.DictReader((out/"per_query.csv").open(encoding="utf-8-sig",newline=""))}
    final_ratings=defaultdict(dict);method_count=0
    for qid,q in queries.items():
        available=q["candidate_ids"]; cands=set(available)
        result=load(out/"queries"/(qid+".json"));pids=[p["id"] for p in result["papers"]]
        check(pids==available,qid+" presentation papers")
        for p in result["papers"]:check(p["grade"]==labels[qid][p["id"]],qid+" display grade")
        for method in METHODS:
            ranked=[pids[i] for i in result["ranks"][method]]
            check(len(ranked)==len(cands) and set(ranked)==cands,qid+" dropped papers")
            score=assess(ranked,labels[qid])
            for key,value in score.items():
                close(value,per[qid][method][key],qid+" "+key)
                close(value,result["scores"][method][key],qid+" exported "+key)
                column={"p5":"P@5","hits5":"high_relevance_in_top5","ndcg5":"ndcg@5"}[key]
                close(value,float(csv_by_key[(qid,method)][column]),qid+" CSV "+key)
                if method=="source":close(value,official_source[qid][key],qid+" official SPECTER")
            final_ratings[qid][method]=score;method_count+=1
    for split,info in summary["splits"].items():
        for facet in ["all", *info["facet_scores"]]:
            group=[qid for qid,q in queries.items() if q["split"]==split and (facet=="all" or facet==q["facet"])]
            ref=info["scores"] if facet=="all" else info["facet_scores"][facet]
            for method in METHODS:
                for key in ("ndcg5","p5","hits5"):
                    close(statistics.mean(final_ratings[q][method][key] for q in group),ref[method][key],f"{split}/{facet}/{method}/{key}")
    try:
        import numpy
        dense=True
    except ImportError:
        dense=False
    sample=sorted(queries,key=lambda q:hash_bytes(("matrix-check:"+q).encode()))[:5]
    walks={}
    for qid in sample:
        q=queries[qid]; result=load(out/"queries"/(qid+".json"))
        walks[qid]=validate_walk(qid,[docs[i] for i in q["candidate_ids"]],result,summary["graph_share"],dense)
    topics=load(data/"topics.json")
    for q in topics:
        qid=q["id"]; result=load(out/"queries"/(qid+".json"));ps=q["papers"]
        check([p["id"] for p in ps]==q["candidate_ids"],qid+" source papers")
        check(not any(p["grade"] is not None for p in result["papers"]),qid+" unexpected human judgement")
        for perm in result["ranks"].values():check(sorted(perm)==list(range(len(ps))),qid+" incomplete open-topic pool")
        walks[qid]=validate_walk(qid,ps,result,summary["graph_share"],dense)
    return {"passed":True,"source":source_report,"references":reference_report,
            "frozen_input_sha256":summary["input_sha256"],"scored_queries":len(queries),"checked_query_method_combinations":method_count,
            "metrics":"Every system's top five rescored against independent, upstream adjudicated labels; exact to 1e-11 in CSV, per-query JSON, overall and facet aggregates.",
            "separate_open_topics_without_human_labels":len(topics),"walk_validation":{"solver":"dense numpy.linalg.solve" if dense else "independent probability iteration",
            "sample_method":"Five fixed SHA256-selected benchmark queries and every open topic; both direct and combined graphs.",
            "samples":walks,"max_abs_difference_exported_probabilities":max(walks.values())}}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data")
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    parser.add_argument("--output",type=Path,default=ROOT/"work"/"audit.json")
    args=parser.parse_args();record=audit(ROOT,args.data,args.results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Passed {record['checked_query_method_combinations']} rankings; {len(record['walk_validation']['samples'])} independent graph checks.")
