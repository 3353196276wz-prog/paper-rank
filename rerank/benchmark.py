"""Three-way comparison on the frozen CSFCube test split.

  pure LLM        upstream Paper-Agent semantic filter over every candidate; kept papers in source order
  pure statistic  jieba -> BM25F + TF-IDF -> RRF
  hybrid          statistical rerank -> only its top-20 reach the LLM -> RRF of the two orders

A Naive Bayes fourth route (Bernoulli and multinomial forms, trained on dev judgements only) is
reported next to them. The original system (ranker.py) is imported read-only as a reference and
never modified. Run `python -m rerank.benchmark --all` to evaluate with the cached LLM judgements
and regenerate the figure, the table and the report.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ranker import rank as original_rank  # noqa: E402  (the original system, read-only)
from run import metrics as original_metrics  # noqa: E402  (only to cross-check evaluate())

from rerank import llm_judge, routes, scoring  # noqa: E402
from rerank.scoring import MultinomialNaiveBayes, NaiveBayesRelevance  # noqa: E402
from rerank.tokenize import tokenize, tokenize_document  # noqa: E402

OUTPUT = ROOT / "rerank" / "output"
RELEVANT = 2
MAIN = ("llm", "stat", "hybrid")
ORIGINAL_TEXT_LANES = ("source", "bm25", "text", "fusion")
LANES = {
    "llm": "纯LLM",
    "stat": "纯统计",
    "hybrid": "混合",
    "bm25": "BM25F",
    "tfidf": "TF-IDF",
    "source": "来源原序",
    "original_fusion": "原系统·无图融合",
    "original_graph": "原系统·引用图",
    "original_full": "原系统全流程",
}
# key -> (label, what the classifier looks at); every form reads title twice plus abstract.
NB_MODELS = {
    "bernoulli": ("伯努利·查询词是否出现", "每个查询词在候选里出现与否各计一项"),
    "bernoulli_matches": ("伯努利·只看命中的查询词", "只统计出现在候选里的查询词"),
    "multinomial": ("多项式·候选整袋词（课件形式）", "候选标题和摘要的全部词频，不看查询"),
    "multinomial_query": ("多项式·命中的查询词", "候选里出现的查询词及其出现次数"),
}
NB_SHORT = {"bernoulli": "伯努利", "bernoulli_matches": "伯努利(仅命中)",
            "multinomial": "多项式(课件形式)", "multinomial_query": "多项式(查询词)"}
NB_WEIGHTS = (0.0, 0.2, 0.33, 0.5, 1.0)
for _model, _short in NB_SHORT.items():
    LANES[f"nb_{_model}"] = f"朴素贝叶斯·{_short}"
    LANES[f"stat_nb_{_model}"] = f"统计+{_short}"
    LANES[f"hybrid_nb_{_model}"] = f"混合+{_short}"
METRICS = ("ndcg5", "p5", "hits5", "recall20", "mrr")
BOOTSTRAP, ROUNDS = 2026, 5000


def data_dir():
    """Prefer the frozen course data; fall back to the rebuild of the same pinned CSFCube revision."""
    frozen = ROOT / "data"
    if (frozen / "papers.json").is_file():
        return frozen, "frozen data/ (course package)"
    rebuilt = ROOT / "rerank" / "data"
    if not (rebuilt / "papers.json").is_file():
        from rerank import build_data
        print("No frozen data/ here: rebuilding the pool into rerank/data ...", flush=True)
        build_data.build(build_data.CACHE, rebuilt, rebuilt / "openalex_snapshot.json")
    return rebuilt, "rebuilt from the CSFCube revision pinned in scripts/prepare_csfcube.py"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def evaluate(ranking, grades):
    """nDCG@5 with the original's gain and discount (cross-checked against run.metrics), recall@20, MRR."""
    def dcg(values):
        return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(values, 1))

    top = [grades[i] for i in ranking[:5]]
    hits = sum(g >= RELEVANT for g in top)
    total = sum(g >= RELEVANT for g in grades)
    first = next((p for p, i in enumerate(ranking, 1) if grades[i] >= RELEVANT), None)
    return {
        "ndcg5": dcg(top) / dcg(sorted(grades, reverse=True)[:5]) if any(grades) else 0.0,
        "p5": hits / 5,
        "hits5": hits,
        "recall20": sum(grades[i] >= RELEVANT for i in ranking[:20]) / total if total else 0.0,
        "mrr": 1 / first if first else 0.0,
    }


def pool(query, papers, qrels, tokens):
    """Docs in source order, their grades and jieba tokens (tokenised once per paper)."""
    docs = [papers[str(k)] for k in query["candidate_ids"]]
    for d in docs:
        if str(d["id"]) not in tokens:
            tokens[str(d["id"])] = tokenize_document(d)
    grades = [int(qrels[query["id"]][str(d["id"])]) for d in docs]
    return docs, grades, [tokens[str(d["id"])] for d in docs]


def document_words(tokenised):
    """The text the Naive Bayes forms read: title twice, then abstract, the fields BM25F scores."""
    return tokenised["title"] * 2 + tokenised["abstract"]


def nb_sample(model, terms, words, label):
    """One training example in the representation each Naive Bayes form expects."""
    if model.startswith("bernoulli"):
        return (set(terms), words, label)
    if model == "multinomial":
        return (words, label)
    allowed = set(terms)
    return ([word for word in words if word in allowed], label)


def nb_fit(model, samples):
    if model.startswith("bernoulli"):
        return NaiveBayesRelevance(alpha=1.0).fit(samples)
    return MultinomialNaiveBayes(alpha=1.0).fit(samples)


def nb_scores(model, fitted, terms, tokenised):
    if model.startswith("bernoulli"):
        return fitted.scores(terms, tokenised, absence=model == "bernoulli")
    if model == "multinomial":
        return fitted.scores([document_words(t) for t in tokenised])
    allowed = set(terms)
    return fitted.scores([[word for word in document_words(t) if word in allowed] for t in tokenised])


def select_naive_bayes(queries, qrels, papers, tokens):
    """Leave-one-seed-out cross-validation on the development split.

    For every Naive Bayes form: fit on the other seeds, score the held-out ones, and measure it alone
    and fused into the statistical rerank at each weight. The weight a form may carry into the test
    evaluation is the best one, or 0 when fusion does not beat the plain statistical rerank.
    Development judgements are the only labels any of this sees.
    """
    dev = [q for q in queries if q["split"] == "dev"]
    seeds = sorted({q["query_seed_id"] for q in dev})
    pools, samples = {}, {model: [] for model in NB_MODELS}
    for q in dev:
        _, grades, tokenised = pool(q, papers, qrels, tokens)
        terms = tokenize(q["text"])
        pools[q["id"]] = (terms, tokenised, grades, routes.statistical(q["text"], tokenised)["stat"])
        for t, grade in zip(tokenised, grades):
            words = document_words(t)
            for model in NB_MODELS:
                samples[model].append((nb_sample(model, terms, words, grade >= RELEVANT), q["id"]))
    collected = defaultdict(list)
    for q in dev:
        collected[("stat", 0.0)].append(evaluate(pools[q["id"]][3], pools[q["id"]][2])["ndcg5"])
    for held in seeds:
        training = {q["id"] for q in dev if q["query_seed_id"] != held}
        for model in NB_MODELS:
            fitted = nb_fit(model, [sample for sample, qid in samples[model] if qid in training])
            for q in dev:
                if q["query_seed_id"] != held:
                    continue
                terms, tokenised, grades, stat = pools[q["id"]]
                ranking = scoring.order(nb_scores(model, fitted, terms, tokenised))
                collected[(model, 0.0)].append(evaluate(ranking, grades)["ndcg5"])
                for weight in NB_WEIGHTS[1:]:
                    fused, _ = scoring.rrf([stat, ranking], len(grades), scoring.RRF_K, weights=[1.0, weight])
                    collected[(model, weight)].append(evaluate(fused, grades)["ndcg5"])
    stat = statistics.mean(collected[("stat", 0.0)])
    fitted = {model: nb_fit(model, [sample for sample, _ in samples[model]]) for model in NB_MODELS}
    models = {}
    for model in NB_MODELS:
        table = {weight: statistics.mean(collected[(model, weight)]) for weight in NB_WEIGHTS}
        best = max(NB_WEIGHTS[1:], key=lambda weight: (table[weight], -weight))
        models[model] = {
            "label": NB_MODELS[model][0], "features": NB_MODELS[model][1],
            "vocabulary": len(fitted[model].stats) if model.startswith("bernoulli") else fitted[model].vocabulary,
            "cv_standalone": table[0.0], "cv_fused": {str(w): table[w] for w in NB_WEIGHTS[1:]},
            "weight": best if table[best] > stat + 1e-12 else 0.0,
        }
    selection = {
        "training_split": "dev", "training_queries": len(dev), "training_pairs": len(samples["bernoulli"]),
        "alpha": 1.0, "folds": len(seeds),
        "cv": "leave-one-seed-out on dev, macro nDCG@5", "cv_stat": stat,
        "in_main_hybrid": False,
        "note": "No Naive Bayes list is part of the three main lanes; they were fixed before any Naive Bayes "
                "was tried. Each form is reported alone and fused at fixed weights, for comparison only.",
        "models": models,
    }
    return fitted, selection


def assemble(stat, batches, cache, size):
    """Cached keep decisions -> LLM lanes. A lane exists only once every batch it needs is judged."""
    lanes = {}
    judged = {"pure_kept": None, "cascade_judged": [], "cascade_kept": []}
    pure = [b for b in batches if b["kind"] == "pure"]
    if pure and all(b["uid"] in cache["batches"] for b in pure):
        kept = [b["indices"][k] for b in pure for k in cache["batches"][b["uid"]]["keep"]]
        judged["pure_kept"] = kept
        lanes["llm"] = routes.llm_only(range(size), kept)
    cascade = [b for b in batches if b["kind"] == "cascade"]
    if cascade and cascade[0]["uid"] in cache["batches"]:
        indices = cascade[0]["indices"]
        judged["cascade_judged"] = indices
        judged["cascade_kept"] = [indices[k] for k in cache["batches"][cascade[0]["uid"]]["keep"]]
        for name in [n for n in stat if n == "stat" or n.startswith("stat_")]:
            lanes["hybrid" if name == "stat" else "hybrid_" + name[5:]] = routes.hybrid(
                stat[name], indices, judged["cascade_kept"], size)
    return lanes, judged


def nb_records(rankings, stat_ranking, judged, grades):
    """Per-query effect of adding each Naive Bayes order at fixed RRF weights (a post-hoc illustration)."""
    size = len(grades)
    out = {}
    for model, ranking in rankings.items():
        record = out[model] = {"standalone": evaluate(ranking, grades), "stat": {}, "hybrid": {}}
        for weight in NB_WEIGHTS[1:]:
            fused, _ = scoring.rrf([stat_ranking, ranking], size, scoring.RRF_K, weights=[1.0, weight])
            record["stat"][str(weight)] = evaluate(fused, grades)["ndcg5"]
            record["hybrid"][str(weight)] = (
                evaluate(routes.hybrid(fused, judged["cascade_judged"], judged["cascade_kept"], size), grades)["ndcg5"]
                if judged["cascade_judged"] else None)
    return out


def paired(rows, left, right):
    """Mean difference of two per-query values with the seed-bootstrap interval, relative to `right`."""
    rows = [r for r in rows if left(r) is not None and right(r) is not None]
    if not rows:
        return None
    deltas = [(r["seed"], left(r) - right(r)) for r in rows]
    base = statistics.mean(right(r) for r in rows)
    mean = statistics.mean(v for _, v in deltas)
    return {"queries": len(rows), "mean_delta": mean, "ci95": interval(deltas),
            "relative_pct": 100 * mean / base if base else 0.0}


def nb_test_summary(rows):
    rows = [r for r in rows if r.get("nb")]
    if not rows:
        return None
    weights = [str(w) for w in NB_WEIGHTS[1:]]
    stat_base = lambda r: r["lanes"]["stat"]["ndcg5"]  # noqa: E731
    out = {}
    for model in NB_MODELS:
        lane = f"nb_{model}"
        value = lambda r, w: r["nb"][model]["stat"][w]  # noqa: E731
        entry = {"standalone": mean_scores(rows, [lane])[lane], "stat_fused": {w: statistics.mean(value(r, w) for r in rows) for w in weights},
                 "standalone_minus_stat": paired(rows, lambda r: r["lanes"][lane]["ndcg5"], stat_base),
                 "stat_fused_minus_stat": {w: paired(rows, lambda r, w=w: value(r, w), stat_base) for w in weights}}
        with_hybrid = [r for r in rows if r["nb"][model]["hybrid"]["0.2"] is not None]
        if with_hybrid:
            fused_hybrid = lambda r, w: r["nb"][model]["hybrid"][w]  # noqa: E731
            hybrid_base = lambda r: r["lanes"]["hybrid"]["ndcg5"]  # noqa: E731
            entry["hybrid_fused"] = {w: statistics.mean(fused_hybrid(r, w) for r in with_hybrid) for w in weights}
            entry["hybrid_fused_minus_hybrid"] = {w: paired(with_hybrid, lambda r, w=w: fused_hybrid(r, w), hybrid_base) for w in weights}
        out[model] = entry
    return out


def random_order_score(rows, draws=200):
    """Mean nDCG@5 of a random ranking of every pool: what an order that knows nothing about the query is worth."""
    rng = random.Random(BOOTSTRAP)
    per_query = []
    for r in rows:
        order = list(range(r["count"]))
        per_query.append(statistics.mean(evaluate(rng.sample(order, len(order)), r["grades"])["ndcg5"]
                                         for _ in range(draws)))
    return statistics.mean(per_query)


def filter_quality(grades, kept):
    """How the pure-LLM keep decisions split over the human grades."""
    kept = set(kept)
    high = [i for i, g in enumerate(grades) if g >= RELEVANT]
    zero = [i for i, g in enumerate(grades) if g == 0]
    return {
        "kept_share": len(kept) / len(grades),
        "high_relevance_kept": sum(i in kept for i in high) / len(high) if high else None,
        "zero_relevance_kept": sum(i in kept for i in zero) / len(zero) if zero else None,
    }


def cost(batches, cache):
    """What one query spends on the LLM: calls and tokens of the exact prompts and answers."""
    calls = prompt = completion = 0
    for batch in batches:
        entry = cache["batches"].get(batch["uid"])
        if entry is None:
            return None
        usage = entry.get("judge", {}).get("usage") or {}
        calls += 1
        prompt += usage.get("prompt_tokens") or batch["prompt_tokens"]
        completion += usage.get("completion_tokens") or llm_judge.count_tokens(entry["raw"])
    return {"calls": calls, "prompt_tokens": prompt, "completion_tokens": completion,
            "tokens": prompt + completion}


def full_pipeline(topic, docs, kept):
    """The original system as deployed: upstream LLM filter first, then Paper Rank's graph rerank of the survivors.

    Dropped papers follow in source order so the result is a complete ranking; the LLM spend equals the pure lane.
    """
    kept = list(kept)
    if not kept:
        return list(range(len(docs)))
    order = original_rank(topic, [docs[i] for i in kept])["ranks"]["graph"]
    survivors = set(kept)
    return [kept[i] for i in order] + [i for i in range(len(docs)) if i not in survivors]


def run(split, directory):
    papers = {str(p["id"]): p for p in load_json(directory / "papers.json")}
    queries = load_json(directory / "queries.json")
    qrels = load_json(directory / "qrels.json")
    cache = llm_judge.load()
    tokens = {}
    started = time.perf_counter()
    fitted, selection = select_naive_bayes(queries, qrels, papers, tokens)
    selection["seconds"] = time.perf_counter() - started
    rows, plans, docs_by_query, reproduction = [], [], {}, {name: [] for name in ORIGINAL_TEXT_LANES}
    for query in queries:
        if query["split"] != split:
            continue
        docs, grades, tokenised = pool(query, papers, qrels, tokens)
        started = time.perf_counter()
        stat = routes.statistical(query["text"], tokenised)
        elapsed = (time.perf_counter() - started) * 1000
        # The Naive Bayes lanes are only meaningful out of sample: on the dev split they would score their own training data.
        nb_rankings = {}
        if split == "test":
            terms = tokenize(query["text"])
            for model in NB_MODELS:
                nb_rankings[model] = scoring.order(nb_scores(model, fitted[model], terms, tokenised))
                routes.add_list(stat, "nb_" + model, nb_rankings[model], selection["models"][model]["weight"])
        batches = llm_judge.plan(query["text"], docs, stat["stat"])
        llm_lanes, judged = assemble(stat, batches, cache, len(docs))
        original = original_rank(query["text"], docs)
        ranks = {"source": list(range(len(docs))), **stat, **llm_lanes,
                 "original_fusion": original["ranks"]["fusion"], "original_graph": original["ranks"]["graph"]}
        if judged["pure_kept"] is not None:
            ranks["original_full"] = full_pipeline(query["text"], docs, judged["pure_kept"])
        for name in ORIGINAL_TEXT_LANES:
            reproduction[name].append(original_metrics(original["ranks"][name], grades)["ndcg5"])
        seed = str(query.get("query_seed_id") or query.get("seed_id") or query["id"])
        rows.append({
            "id": query["id"], "seed": seed, "facet": query["facet"], "count": len(docs),
            "judged_positive": sum(g >= RELEVANT for g in grades), "stat_milliseconds": elapsed,
            "with_references": sum(bool(d.get("referenced_works")) for d in docs),
            "lanes": {name: evaluate(order, grades) for name, order in ranks.items()},
            "filter": filter_quality(grades, judged["pure_kept"]) if judged["pure_kept"] is not None else None,
            "nb": nb_records(nb_rankings, stat["stat"], judged, grades) if nb_rankings else None,
            "cost": {
                "llm": cost([b for b in batches if b["kind"] == "pure"], cache),
                "hybrid": cost([b for b in batches if b["kind"] == "cascade"], cache),
            },
            "ranks": ranks, "judged": judged, "grades": grades, "docs": docs, "topic": query["text"],
        })
        plans.append((query["id"], batches))
        docs_by_query[query["id"]] = {"topic": query["text"], "docs": docs}
    return {
        "rows": rows, "plans": plans, "docs_by_query": docs_by_query, "cache": cache,
        "reproduction": {name: statistics.mean(v) for name, v in reproduction.items() if v},
        "nb": {**selection, "test": nb_test_summary(rows),
               "random_order_ndcg5": random_order_score(rows) if any(r["nb"] for r in rows) else None},
    }


def llm_plans(split, only=None):
    """Batches a split needs, shared by llm_judge's emit / ingest / api commands."""
    directory, _ = data_dir()
    state = run(split, directory)
    return [(qid, batches) for qid, batches in state["plans"] if only in (None, qid)], state["docs_by_query"]


def mean_scores(rows, names):
    return {name: {"queries": sum(name in r["lanes"] for r in rows),
                   **{metric: statistics.mean(r["lanes"][name][metric] for r in rows if name in r["lanes"])
                      for metric in METRICS}}
            for name in names if any(name in r["lanes"] for r in rows)}


def summarize(rows):
    scores = mean_scores(rows, LANES)
    facets = sorted({r["facet"] for r in rows})
    return scores, {facet: mean_scores([r for r in rows if r["facet"] == facet], MAIN) for facet in facets}


def filter_summary(rows):
    rows = [r["filter"] for r in rows if r["filter"]]
    if not rows:
        return None
    out = {"queries": len(rows), "kept_share": statistics.mean(r["kept_share"] for r in rows)}
    for key in ("high_relevance_kept", "zero_relevance_kept"):
        values = [r[key] for r in rows if r[key] is not None]
        out[key] = statistics.mean(values) if values else None
    return out


def cost_summary(rows):
    out = {"candidates_per_query": statistics.mean(r["count"] for r in rows),
           "stat_milliseconds_per_query": statistics.mean(r["stat_milliseconds"] for r in rows)}
    for lane in ("llm", "hybrid"):
        complete = [r["cost"][lane] for r in rows if r["cost"][lane]]
        if not complete:
            out[lane] = None
            continue
        out[lane] = {key: statistics.mean(c[key] for c in complete)
                     for key in ("calls", "prompt_tokens", "completion_tokens", "tokens")}
        out[lane]["totals"] = {key: sum(c[key] for c in complete)
                               for key in ("calls", "prompt_tokens", "completion_tokens", "tokens")}
        out[lane]["queries"] = len(complete)
    if out["llm"] and out["hybrid"]:
        share = 100 * out["hybrid"]["totals"]["tokens"] / out["llm"]["totals"]["tokens"]
        out["hybrid_share_of_llm_pct"] = share
        out["saved_pct"] = 100 - share
        out["calls_saved_pct"] = 100 * (1 - out["hybrid"]["totals"]["calls"] / out["llm"]["totals"]["calls"])
    return out


def interval(deltas):
    """95% percentile interval of the mean difference, resampling whole query seeds (run.interval's scheme)."""
    groups = list({seed: [v for s, v in deltas if s == seed] for seed, _ in deltas}.values())
    rng = random.Random(BOOTSTRAP)
    values = []
    for _ in range(ROUNDS):
        values.append(statistics.mean([v for group in rng.choices(groups, k=len(groups)) for v in group]))
    values.sort()
    return [values[124], values[4874]]


def compare(rows, left, right):
    rows = [r for r in rows if left in r["lanes"] and right in r["lanes"]]
    if not rows:
        return None
    deltas = [(r["seed"], r["lanes"][left]["ndcg5"] - r["lanes"][right]["ndcg5"]) for r in rows]
    base = statistics.mean(r["lanes"][right]["ndcg5"] for r in rows)
    mean = statistics.mean(v for _, v in deltas)
    return {
        "queries": len(rows), "mean_delta": mean, "ci95": interval(deltas),
        "relative_gain_pct": 100 * mean / base if base else 0.0,
        "win_tie_loss": [sum(v > 1e-12 for _, v in deltas), sum(abs(v) <= 1e-12 for _, v in deltas),
                         sum(v < -1e-12 for _, v in deltas)],
    }


def sensitivity(rows):
    """Post-hoc checks on the cached judgements. Reported for transparency, never used to pick a setting."""
    rows = [r for r in rows if r["judged"]["cascade_judged"] and r["judged"]["pure_kept"] is not None]
    if not rows:
        return None
    rrf_k, stat_k, strict = {}, {}, []
    for k in (0, 10, 20, 60, 100):
        hybrid, stat = [], []
        for r in rows:
            order = routes.hybrid(r["ranks"]["stat"], r["judged"]["cascade_judged"], r["judged"]["cascade_kept"], r["count"], k)
            hybrid.append(evaluate(order, r["grades"])["ndcg5"])
            fused, _ = scoring.rrf([r["ranks"]["bm25"], r["ranks"]["tfidf"]], r["count"], k)
            stat.append(evaluate(fused, r["grades"])["ndcg5"])
        rrf_k[str(k)] = statistics.mean(hybrid)
        stat_k[str(k)] = statistics.mean(stat)
    for r in rows:
        kept, judged = set(r["judged"]["cascade_kept"]), set(r["judged"]["cascade_judged"])
        order = ([i for i in r["ranks"]["stat"] if i in kept] + [i for i in r["ranks"]["stat"] if i in judged - kept]
                 + [i for i in r["ranks"]["stat"] if i not in judged])
        strict.append(evaluate(order, r["grades"])["ndcg5"])
    return {"hybrid_ndcg5_by_rrf_k": rrf_k, "stat_ndcg5_by_rrf_k": stat_k,
            "strict_cascade_ndcg5": statistics.mean(strict)}


def ranking_json(row):
    """Per-query fusion ranking: every lane's order plus the hybrid list with grades and RRF scores."""
    ranks, judged = row["ranks"], row["judged"]
    size = len(row["docs"])
    stat_position = scoring.positions(ranks["stat"])
    if "hybrid" in ranks:
        _, scores = routes.fuse(ranks["stat"], routes.keep_order(judged["cascade_judged"], judged["cascade_kept"]), size)
    else:
        scores = [0.0] * size
    cascade_judged, cascade_kept = set(judged["cascade_judged"]), set(judged["cascade_kept"])
    pure_kept = set(judged["pure_kept"] or ())
    order = ranks.get("hybrid", ranks["stat"])
    return json.dumps({
        "query_id": row["id"], "facet": row["facet"], "topic": row["topic"], "candidates": size,
        "high_relevance": row["judged_positive"],
        "lanes": {name: [row["docs"][i].get("id") for i in ranking] for name, ranking in ranks.items()},
        "hybrid_ranking": [{
            "rank": position, "id": row["docs"][i].get("id"), "title": row["docs"][i].get("title"),
            "grade": row["grades"][i], "source_rank": i + 1, "stat_rank": stat_position[i],
            "llm_judged": i in cascade_judged, "llm_kept": i in cascade_kept,
            "pure_llm_kept": i in pure_kept if judged["pure_kept"] is not None else None,
            "rrf_score": round(scores[i], 6),
        } for position, i in enumerate(order, 1)],
    }, ensure_ascii=False, indent=1)


def build_results(state, split, directory, origin):
    rows = state["rows"]
    scores, facet_scores = summarize(rows)
    published = ROOT / "results" / "summary.json"
    published = load_json(published)["splits"].get(split) if published.is_file() else None
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": split,
        "labels": LANES,
        "data": {"directory": directory.relative_to(ROOT).as_posix(), "origin": origin,
                 "sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                            for name in ("papers.json", "queries.json", "qrels.json")}},
        "config": {"cascade_top": routes.CASCADE_TOP, "rrf_k": scoring.RRF_K, "llm_batch_size": llm_judge.BATCH_SIZE,
                   "llm_abstract_chars": llm_judge.ABSTRACT_CHARS, "tokenizer": "jieba precise mode + HMM",
                   "token_counter": "tiktoken cl100k_base" if llm_judge._ENCODER else "character estimate",
                   "high_relevance_min": RELEVANT, "bootstrap_seed": BOOTSTRAP, "bootstrap_rounds": ROUNDS},
        "judges": sorted({json.dumps(v["judge"], ensure_ascii=False, sort_keys=True)
                          for v in state["cache"]["batches"].values()}),
        "judged_batches": len(state["cache"]["batches"]),
        "naive_bayes": state["nb"],
        "counts": {"queries": len(rows), "seeds": len({r["seed"] for r in rows}),
                   "candidates": sum(r["count"] for r in rows),
                   "high_relevance": sum(r["judged_positive"] for r in rows),
                   "candidates_with_references": sum(r["with_references"] for r in rows),
                   "queries_with_all_three_lanes": sum(all(lane in r["lanes"] for lane in MAIN) for r in rows)},
        "scores": scores,
        "facet_scores": facet_scores,
        "comparisons": {f"{left}_minus_{right}": compare(rows, left, right)
                        for left, right in (("hybrid", "llm"), ("hybrid", "stat"), ("stat", "llm"),
                                            ("original_full", "llm"), ("hybrid", "original_full"))},
        "filter_quality": filter_summary(rows),
        "cost": cost_summary(rows),
        "sensitivity": sensitivity(rows),
    }
    if published:
        results["original_check"] = {
            "published": {name: published["scores"][name]["ndcg5"] for name in ORIGINAL_TEXT_LANES + ("direct", "graph")},
            "recomputed_text_lanes": state["reproduction"],
            "max_abs_diff_text_lanes": max(abs(state["reproduction"][n] - published["scores"][n]["ndcg5"])
                                           for n in state["reproduction"]) if state["reproduction"] else None,
            "recomputed_graph_ndcg5": scores.get("original_graph", {}).get("ndcg5"),
            "published_candidates_with_references": published.get("totals", {}).get("has_refs"),
            "note": "Recomputed graph lanes use the OpenAlex snapshot resolved on the run date; the frozen "
                    "course package carries an older one.",
        }
    return results


def write_outputs(state, results, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "per_query.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query", "seed", "facet", "candidates", "high_relevance", "lane", *METRICS,
                         "llm_calls", "llm_tokens"])
        for r in state["rows"]:
            for lane, values in r["lanes"].items():
                c = r["cost"].get(lane)
                writer.writerow([r["id"], r["seed"], r["facet"], r["count"], r["judged_positive"], lane,
                                 *[round(values[m], 6) for m in METRICS],
                                 c["calls"] if c else 0, c["tokens"] if c else 0])
    rankings = out / "rankings"
    rankings.mkdir(exist_ok=True)
    written = set()
    for r in state["rows"]:
        name = f"{r['id']}.json"
        (rankings / name).write_text(ranking_json(r), encoding="utf-8")
        written.add(name)
    # The folder belongs to this run: drop rankings left behind by a run of another split or an older version.
    for stale in rankings.glob("*.json"):
        if stale.name not in written:
            stale.unlink()


def original_untouched():
    """SHA-256 of every file outside rerank/, compared with the list recorded before rerank/ existed."""
    baseline = ROOT / "rerank" / "original_files.sha256.json"
    if not baseline.is_file():
        return None
    expected = json.loads(baseline.read_text(encoding="utf-8"))
    changed = [name for name, digest in expected.items()
               if not (ROOT / name).is_file() or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    return {"files": len(expected), "changed": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--out", type=Path, help="default: rerank/output for test, rerank/output/dev for dev")
    parser.add_argument("--all", action="store_true", help="also regenerate the figure, table and report")
    parser.add_argument("--require-llm", action="store_true", help="fail when LLM judgements are incomplete")
    args = parser.parse_args()
    directory, origin = data_dir()
    state = run(args.split, directory)
    results = build_results(state, args.split, directory, origin)
    results["original_files"] = original_untouched()
    write_outputs(state, results, args.out or (OUTPUT if args.split == "test" else OUTPUT / args.split))
    nb = results["naive_bayes"]
    print(f"split={args.split} queries={results['counts']['queries']} candidates={results['counts']['candidates']}"
          f" with_all_three_lanes={results['counts']['queries_with_all_three_lanes']}")
    for lane, values in results["scores"].items():
        print(f"  {LANES[lane]:<22} nDCG@5={values['ndcg5']:.4f} P@5={values['p5']:.4f} hits@5={values['hits5']:.2f}"
              f" R@20={values['recall20']:.4f} MRR={values['mrr']:.4f} (n={values['queries']})")
    print(f"  naive bayes, dev CV (stat={nb['cv_stat']:.4f}): "
          + ", ".join(f"{model} alone={info['cv_standalone']:.4f} weight={info['weight'] or 0}" for model, info in nb["models"].items()))
    if nb["test"]:
        for model, info in nb["test"].items():
            print(f"    {model:<18} test alone={info['standalone']['ndcg5']:.4f}"
                  f" stat+nb={info['stat_fused']['0.2']:.4f}/{info['stat_fused']['1.0']:.4f}"
                  + (f" hybrid+nb={info['hybrid_fused']['0.2']:.4f}/{info['hybrid_fused']['1.0']:.4f}" if "hybrid_fused" in info else "")
                  + "  (weights 0.2 / 1.0)")
    c = results["cost"]
    if c["llm"] and c["hybrid"]:
        print(f"  cost/query: LLM {c['llm']['calls']:.2f} calls {c['llm']['tokens']:.0f} tokens | hybrid "
              f"{c['hybrid']['calls']:.2f} calls {c['hybrid']['tokens']:.0f} tokens | tokens saved {c['saved_pct']:.1f}%"
              f", calls saved {c['calls_saved_pct']:.1f}%")
    untouched = results["original_files"]
    print("  original file baseline missing" if untouched is None else
          f"  original files: {untouched['files']} checked, {len(untouched['changed'])} changed"
          + (" -> " + ", ".join(untouched["changed"]) if untouched["changed"] else ""))
    if args.require_llm and results["counts"]["queries_with_all_three_lanes"] != results["counts"]["queries"]:
        raise SystemExit("LLM judgements incomplete: python -m rerank.llm_judge status")
    if args.all:
        from rerank import make_figure, make_report
        make_figure.main(results)
        make_report.main(results, state)
    return results


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
