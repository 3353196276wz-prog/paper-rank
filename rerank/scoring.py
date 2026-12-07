"""BM25F, TF-IDF, a Naive Bayes relevance classifier and reciprocal rank fusion.

Standard library only, and independent of ranker.py so the comparison is between two
implementations rather than one implementation run twice.
"""
from collections import Counter
import math

# field, weight, length normalisation (b = 0 leaves short titles unnormalised)
FIELDS = (("title", 2.0, 0.0), ("abstract", 1.0, 0.75))
RRF_K = 60


def order(scores):
    """Best first; ties keep the source order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def positions(indices):
    result = [0] * len(indices)
    for pos, i in enumerate(indices, 1):
        result[i] = pos
    return result


def _field_counts(document):
    return {name: Counter(document.get(name) or ()) for name, _, _ in FIELDS}


def _average_lengths(counts):
    total = len(counts)
    return {
        name: (sum(sum(c[name].values()) for c in counts) / total or 1.0)
        for name, _, _ in FIELDS
    }


def _saturation(count, k1):
    return count * (k1 + 1) / (count + k1)


def bm25f(query, documents, *, k1=1.5, weights=None):
    """Robertson/Zaragoza/Taylor BM25F: per-field tf with its own length norm, shared idf.

    query: Counter of query tokens; documents: tokenised docs (see tokenize.tokenize_document).
    weights optionally overrides the field weights, e.g. {"title": 1.0}.
    """
    weights = weights or {}
    counts = [_field_counts(d) for d in documents]
    average = _average_lengths(counts)
    total = len(counts)
    weighted = []
    for c in counts:
        tf = Counter()
        for name, weight, b in FIELDS:
            weight = weights.get(name, weight)
            field = c[name]
            length = sum(field.values())
            norm = 1 - b + b * length / average[name] if length else 1.0
            for term, frequency in field.items():
                tf[term] += weight * frequency / norm
        weighted.append(tf)
    frequency = Counter()
    for tf in weighted:
        frequency.update(tf.keys())
    idf = {term: math.log(1 + (total - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}
    scores = []
    for tf in weighted:
        scores.append(sum(idf.get(term, 0.0) * _saturation(tf[term], k1) for term in query if term in tf))
    return scores


def tfidf(query, documents):
    """Cosine of log-tf · smoothed-idf vectors; a term in the title counts twice, as in the original protocol.

    query: Counter of query tokens; documents: tokenised docs (see tokenize.tokenize_document).
    """
    counts = []
    for d in documents:
        combined = Counter()
        for name, weight, _ in FIELDS:
            for term, frequency in Counter(d.get(name) or ()).items():
                combined[term] += weight * frequency
        counts.append(combined)
    total = len(counts)
    frequency = Counter()
    for c in counts:
        frequency.update(c.keys())

    def idf(term):
        return 1 + math.log((1 + total) / (1 + frequency[term]))

    def norm(vector):
        return math.sqrt(sum(x * x for x in vector.values())) or 1.0

    # Terms absent from every candidate cannot overlap anything, so they are left out of both vectors.
    query_vector = {t: (1 + math.log(f)) * idf(t) for t, f in query.items() if t in frequency}
    query_norm = norm(query_vector)
    scores = []
    for c in counts:
        vector = {term: (1 + math.log(f)) * idf(term) for term, f in c.items()}
        overlap = sum(vector[t] * query_vector[t] for t in query_vector if t in vector)
        scores.append(overlap / (norm(vector) * query_norm))
    return scores


class NaiveBayesRelevance:
    """Bernoulli Naive Bayes over "query term w occurs in the candidate" features.

    P(R | d, q) ∝ P(R) · Π_{w∈q} P(x_w | R), x_w ∈ {0, 1}; the binary independence model
    that BM25 descends from. Query terms never seen in training fall back to pooled rates.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.stats = {}
        self.positive = 0
        self.negative = 0

    def fit(self, pairs):
        """pairs: (query terms, document terms, label) with label True for high relevance."""
        present = {"relevant": 0, "other": 0}
        counted = {"relevant": 0, "other": 0}
        rows = {}
        for query_terms, document_terms, label in pairs:
            key = "relevant" if label else "other"
            counted[key] += 1
            document_terms = set(document_terms)
            for term in sorted(set(query_terms)):
                row = rows.setdefault(term, {"relevant": [0, 0], "other": [0, 0]})
                row[key][0] += 1
                row[key][1] += term in document_terms
        self.positive, self.negative = counted["relevant"], counted["other"]
        self.stats = rows
        for key in present:
            present[key] = sum(r[key][1] for r in rows.values())
            counted[key] = sum(r[key][0] for r in rows.values()) or 1
        self.pooled = {
            key: (present[key] + self.alpha) / (counted[key] + 2 * self.alpha) for key in present
        }
        return self

    def _rate(self, term):
        row = self.stats.get(term)
        if row is None:
            return self.pooled["relevant"], self.pooled["other"]
        return (
            (row["relevant"][1] + self.alpha) / (row["relevant"][0] + 2 * self.alpha),
            (row["other"][1] + self.alpha) / (row["other"][0] + 2 * self.alpha),
        )

    def log_odds(self, query_terms, document_terms, absence=True):
        """log P(relevant | d, q) − log P(not relevant | d, q) up to the same normaliser.

        absence=False drops the (1−p)/(1−q) terms for query words the candidate lacks, which gives
        the classic binary independence scoring on matches only.
        """
        document_terms = set(document_terms)
        total = math.log((self.positive + 1.0) / (self.negative + 1.0))
        # Sorted so the float sum does not depend on set iteration order: equal feature patterns must tie exactly.
        for term in sorted(set(query_terms)):
            hit, miss = self._rate(term)
            if term in document_terms:
                total += math.log(hit / miss)
            elif absence:
                total += math.log((1 - hit) / (1 - miss))
        return total

    def scores(self, query_terms, documents, absence=True):
        """Title hits count twice so the classifier sees the same fields as BM25F."""
        return [
            self.log_odds(
                query_terms,
                [t for t in d.get("title") or ()] * 2 + list(d.get("abstract") or ()),
                absence,
            )
            for d in documents
        ]


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes over token counts, the textbook text classifier.

    P(y | x) ∝ P(y) · Π_w P(w | y)^{x_w} with P(w | y) = (N_{y,w} + α) / (N_y + α·|V|): N_{y,w} is how
    often w occurs in the class-y documents, V the training vocabulary. This is the model behind
    sklearn.naive_bayes.MultinomialNB on count vectors; test_rerank checks the numbers against it.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.vocabulary = 0
        self.prior = 0.0
        self.log_ratio = {}

    def fit(self, samples):
        """samples: (token list, label) with label True for the positive class."""
        counts = {True: Counter(), False: Counter()}
        documents = {True: 0, False: 0}
        for tokens, label in samples:
            label = bool(label)
            counts[label].update(tokens)
            documents[label] += 1
        vocabulary = sorted(set(counts[True]) | set(counts[False]))
        self.vocabulary = len(vocabulary)
        self.prior = math.log(documents[True] / documents[False]) if documents[True] and documents[False] else 0.0
        total = {label: sum(counts[label].values()) + self.alpha * self.vocabulary for label in counts}
        self.log_ratio = {
            term: math.log((counts[True][term] + self.alpha) / total[True])
            - math.log((counts[False][term] + self.alpha) / total[False])
            for term in vocabulary
        }
        return self

    def log_odds(self, tokens):
        """log P(positive | x) − log P(negative | x); tokens outside the training vocabulary are ignored."""
        ratio = self.log_ratio
        return self.prior + sum(ratio.get(token, 0.0) for token in tokens)

    def scores(self, documents):
        return [self.log_odds(tokens) for tokens in documents]


def rrf(rankings, size, k=RRF_K, weights=None):
    """score(d) = Σ w_list / (k + rank_list(d)); a list that omits d contributes nothing.

    Ties go to the first list's order (the statistical rerank in every fusion used here); papers
    that list omits sort after every paper it contains, then by pool index.
    """
    scores = [0.0] * size
    for weight, ranked in zip(weights or [1.0] * len(rankings), rankings):
        for position, i in enumerate(ranked, 1):
            scores[i] += weight / (k + position)
    first = [size] * size
    for position, i in enumerate(rankings[0] if rankings else (), 1):
        first[i] = position
    return sorted(range(size), key=lambda i: (-scores[i], first[i], i)), scores
