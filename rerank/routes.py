"""The comparison routes for one candidate pool.

Lanes
- statistical: jieba tokens -> BM25F and TF-IDF -> reciprocal rank fusion (RRF). No labels, no LLM.
- nb:          optional fourth lists from Naive Bayes relevance models trained on dev judgements only.
- llm:         the upstream Paper-Agent semantic filter, i.e. an LLM keeps or drops each paper in
               batches and the kept papers stay in their original order.
- hybrid:      statistical rerank -> only its top-K go to the LLM -> RRF fuses the two orders.

Nothing here mutates the candidate list; every function returns index lists over the input order.
"""
from collections import Counter

from . import scoring
from .tokenize import tokenize

CASCADE_TOP = 20  # equals the upstream filter_batch_size, so the hybrid spends one LLM call per query


def statistical(query_text, documents):
    """The statistical rerank. documents: tokenised docs from tokenize.tokenize_document."""
    query = Counter(tokenize(query_text))
    ranks = {"bm25": scoring.order(scoring.bm25f(query, documents)),
             "tfidf": scoring.order(scoring.tfidf(query, documents))}
    ranks["stat"], _ = scoring.rrf([ranks["bm25"], ranks["tfidf"]], len(documents))
    return ranks


def add_list(ranks, name, ranking, weight):
    """Add a further order under ranks[name], e.g. a Naive Bayes list.

    A positive weight also fuses it into the statistical rerank as ranks["stat_" + name]; weight 0
    keeps the list for reporting without touching the rerank.
    """
    ranks[name] = ranking
    if weight:
        ranks["stat_" + name], _ = scoring.rrf([ranks["stat"], ranking], len(ranking), scoring.RRF_K,
                                                weights=[1.0, weight])


def keep_order(presented, kept):
    """The upstream filter expressed as a ranking: kept papers in presented order, then the dropped ones."""
    kept = set(kept)
    return [i for i in presented if i in kept] + [i for i in presented if i not in kept]


def llm_only(presented, kept):
    """Pure LLM lane over the whole pool."""
    return keep_order(presented, kept)


def fuse(stat_ranking, llm_ranking, size, k=scoring.RRF_K):
    """RRF of the statistical order with an LLM order; papers the LLM never saw get no LLM term."""
    fused, scores = scoring.rrf([stat_ranking, llm_ranking], size, k)
    return fused, scores


def hybrid(stat_ranking, presented, kept, size, k=scoring.RRF_K):
    """Cascade: `presented` are the indices the LLM judged (the statistical top-K), `kept` a subset."""
    fused, _ = fuse(stat_ranking, keep_order(presented, kept), size, k)
    return fused


def ranking_json(query_text, docs, stat_ranking, presented=(), kept=(), k=scoring.RRF_K):
    """End-to-end fusion ranking for one pool, ready to serialise.

    `presented` are the indices the LLM judged (the statistical top-K) and `kept` the subset it kept;
    leave both empty to get the pure statistical rerank with zero LLM calls.
    """
    final, scores = fuse(stat_ranking, keep_order(presented, kept), len(docs), k)
    stat_position = scoring.positions(stat_ranking)
    judged, kept = set(presented), set(kept)
    return {
        "topic": query_text,
        "candidate_count": len(docs),
        "llm_calls": -(-len(presented) // CASCADE_TOP),
        "ranking": [{
            "rank": position,
            "id": docs[i].get("id"),
            "title": docs[i].get("title"),
            "stat_rank": stat_position[i],
            "llm_judged": i in judged,
            "llm_kept": i in kept,
            "rrf_score": round(scores[i], 6),
        } for position, i in enumerate(final, 1)],
    }
