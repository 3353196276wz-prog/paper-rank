"""Interpretable citation reranking, using only the Python standard library."""
from collections import Counter
import math
import re

STOP = frozenset("""a an the and or of at as on in to with from by for into over using via that this
                    these those it its their we our be is are was were have has had can than both
                    such use used using not most which how each also some when then between while""".split())
METHODS = {
    "source": "来源原序",
    "bm25": "BM25",
    "text": "TF-IDF",
    "fusion": "无图融合",
    "direct": "仅直接引用",
    "graph": "引用与共同参考",
}
WALK = .75
GRAPH_SHARE = .35
RRF_K = 10
MAX_WALK_STEPS = 200
WALK_TOLERANCE = 1e-10


def words(text):
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(t) > 1 and t not in STOP]


def lexical_scores(query, docs, *, include_bm25=True):
    counts = [Counter(words(d.get("title")) * 2 + words(d.get("abstract"))) for d in docs]
    query_counts = Counter(words(query))
    document_count = len(counts)
    document_frequencies = Counter()
    for count in counts:
        document_frequencies.update(count.keys())
    idf = {
        term: 1 + math.log((1 + document_count) / (1 + frequency))
        for term, frequency in document_frequencies.items()
    }

    def vector(count):
        return {
            term: (1 + math.log(frequency)) * idf[term]
            for term, frequency in count.items()
            if term in idf
        }

    query_vector = vector(query_counts)
    query_norm = math.sqrt(sum(value * value for value in query_vector.values())) or 1
    tfidf = []
    for count in counts:
        doc_vector = vector(count)
        doc_norm = math.sqrt(sum(value * value for value in doc_vector.values())) or 1
        overlap = sum(doc_vector.get(term, 0) * value for term, value in query_vector.items())
        tfidf.append(overlap / (doc_norm * query_norm))

    bm25 = []
    if include_bm25 and counts:
        lengths = [sum(count.values()) for count in counts]
        average_length = sum(lengths) / document_count or 1
        weights = {
            term: math.log1p((document_count - frequency + .5) / (frequency + .5))
            for term, frequency in document_frequencies.items()
            if term in query_counts
        }
        for count, length in zip(counts, lengths):
            normalization = 1.5 * (.25 + .75 * length / average_length)
            bm25.append(sum(
                weights[term] * count[term] * 2.5 / (count[term] + normalization)
                for term in query_counts
                if term in count
            ))
    return tfidf, bm25


def order(scores):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def positions(indices):
    result = [0] * len(indices)
    for pos, i in enumerate(indices, 1):
        result[i] = pos
    return result


def openalex_id(value):
    return (value or "").strip().rstrip("/").rsplit("/", 1)[-1].upper()


def graph_edges(docs, coupled, *, report_overlap=False):
    ids = [openalex_id(doc.get("openalex_id")) for doc in docs]
    refs = [{openalex_id(r) for r in d.get("referenced_works", []) if r} for d in docs]
    edges = [[] for _ in docs]
    for i in range(len(docs)):
        for j in range(i + 1, len(docs)):
            shared = len(refs[i] & refs[j]) if coupled else 0
            coupling = shared / math.sqrt(len(refs[i]) * len(refs[j])) if shared >= 2 else 0.
            # Bibliographic coupling is symmetric; direct citations retain their direction.
            for left, right in ((i, j), (j, i)):
                direct = bool(ids[right] and ids[right] in refs[left])
                if direct or coupling:
                    overlap = shared if coupling or report_overlap else 0
                    edges[left].append((right, direct + coupling, direct, overlap))
    return edges


def walk(seed, edges):
    probability = seed.copy()
    transitions = []
    for row in edges:
        total = sum(weight for _, weight, *_ in row)
        transitions.append([(target, weight / total) for target, weight, *_ in row] if total else [])
    for step in range(1, MAX_WALK_STEPS + 1):
        dangling = sum(mass for mass, row in zip(probability, transitions) if not row)
        restart = 1 - WALK + WALK * dangling
        next_probability = [restart * mass for mass in seed]
        for source, row in enumerate(transitions):
            for target, weight in row:
                next_probability[target] += WALK * probability[source] * weight
        residual = sum(abs(before - after) for before, after in zip(probability, next_probability))
        probability = next_probability
        if residual < WALK_TOLERANCE:
            break
    if residual >= WALK_TOLERANCE or abs(sum(probability) - 1) > 1e-8:
        raise ArithmeticError("Personalized walk failed to converge to a probability distribution")
    return probability, transitions, step, residual


def blend(seed, pi, connected, base, share):
    """Rerank only graph-supported slots, preserving the no-graph order on ties."""
    scores = [(1 - share) * prior + share * stationary for prior, stationary in zip(seed, pi)]
    eligible = [i for i in base if i in connected]
    preferred = iter(sorted(eligible, key=lambda i: -scores[i]))
    return [next(preferred) if i in connected else i for i in base]


def rank(query, docs, graph_share=GRAPH_SHARE, *, include_walk_edges=False, include_baselines=True):
    """Rank one candidate pool, optionally computing the offline evaluation baselines."""
    if not docs or not 0 <= graph_share <= 1 or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("Expected a nonempty unique pool and a graph share in [0,1]")
    tfidf, bm25 = lexical_scores(query, docs, include_bm25=include_baselines)
    base_text = order(tfidf)
    seed = [
        1 / (RRF_K + source_rank) + 1 / (RRF_K + text_rank)
        for source_rank, text_rank in enumerate(positions(base_text), 1)
    ]
    total = sum(seed)
    seed = [score / total for score in seed]
    base = order(seed)
    ranks = {"source": list(range(len(docs))), "text": base_text}
    if include_baselines:
        ranks["bm25"] = order(bm25)
    ranks["fusion"] = base
    metadata = {}
    variants = (("direct", False), ("graph", True)) if include_baselines else (("graph", True),)
    for name, coupled in variants:
        expose_edges = include_walk_edges and coupled
        edges = graph_edges(docs, coupled, report_overlap=expose_edges)
        pairs = {(min(i, j), max(i, j)) for i, row in enumerate(edges) for j, *_ in row}
        connected = {i for pair in pairs for i in pair}
        stationary, transitions, steps, residual = walk(seed, edges)
        ranks[name] = blend(seed, stationary, connected, base, graph_share)
        incoming = [[] for _ in docs]
        for i, row in enumerate(edges):
            for (j, _, direct, shared), (_, probability) in zip(row, transitions[i]):
                incoming[j].append({
                    "from": i, "direct": direct, "shared": shared,
                    "flow": WALK * stationary[i] * probability,
                })
        for row in incoming:
            row.sort(key=lambda edge: -edge["flow"])
        metadata[name] = {
            "pi": stationary, "connected": sorted(connected), "incoming": incoming,
            "unique_pairs": len(pairs), "steps": steps, "residual": residual,
        }
        if expose_edges:
            metadata[name]["edges"] = [
                {"i": i, "j": j, "probability": probability, "weight": weight,
                 "direct": direct, "shared": shared}
                for i, row in enumerate(edges)
                for (j, weight, direct, shared), (_, probability) in zip(row, transitions[i])
            ]
    return {"ranks": ranks, "seed": seed, "tfidf": tfidf, "bm25": bm25, "details": metadata}


def walk_payload(query, docs, limit):
    """Expose the exact normalized citation transitions and ranks for one ordered pool."""
    result = {
        "status": "empty" if not docs else "ready", "topic": query,
        "selected_count": min(max(limit, 0), len(docs)), "walk_probability": WALK,
        "restart_probability": 1 - WALK, "graph_share": GRAPH_SHARE,
        "steps": 0, "residual": 0.0, "nodes": [], "edges": [],
    }
    if not docs:
        return result
    ranking = rank(query, docs, include_walk_edges=True, include_baselines=False)
    graph = ranking["details"]["graph"]
    ranks = {name: positions(ranking["ranks"][name]) for name in ("text", "fusion", "graph")}
    result.update(
        steps=graph["steps"], residual=graph["residual"], edges=graph["edges"],
        nodes=[
            {"id": paper["id"], "title": paper.get("title") or "", "prior": ranking["seed"][i],
             "stationary": graph["pi"][i], "source_rank": i + 1, "text_rank": ranks["text"][i],
             "fusion_rank": ranks["fusion"][i], "final_rank": ranks["graph"][i]}
            for i, paper in enumerate(docs)
        ],
    )
    return result
