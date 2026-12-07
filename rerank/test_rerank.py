"""Checks for the independent rerank package: python -m unittest rerank.test_rerank"""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run import metrics as original_metrics  # noqa: E402  (cross-check only)

from rerank import benchmark, llm_judge, routes, scoring  # noqa: E402
from rerank.tokenize import tokenize, tokenize_document  # noqa: E402


def doc(identity, title, abstract=""):
    return {"id": identity, "title": title, "abstract": abstract}


class TokenizerChecks(unittest.TestCase):
    def test_english_words_and_stop_words(self):
        self.assertEqual(tokenize("Graph neural networks: a review of methods and applications."),
                         ["graph", "neural", "networks", "review", "methods", "applications"])

    def test_chinese_uses_dictionary_segmentation(self):
        # 「基于」is in the Chinese stop list; the rest falls out of jieba's dictionary.
        self.assertEqual(tokenize("基于引用图的研究论文推荐与阅读顺序"),
                         ["引用", "图", "研究", "论文", "推荐", "阅读", "顺序"])

    def test_fields_are_tokenised_separately(self):
        self.assertEqual(tokenize_document(doc("a", "RDMA 技术相关论文", "We propose a novel approach.")),
                         {"title": ["rdma", "技术", "相关", "论文"], "abstract": ["propose", "novel", "approach"]})


class ScoringChecks(unittest.TestCase):
    def setUp(self):
        self.docs = [tokenize_document(d) for d in (
            doc("title-hit", "Citation graph pagerank", "An index of papers."),
            doc("abstract-hit", "An index", "Graph pagerank over a citation graph of papers."),
            doc("miss", "Unrelated work", "Quantum chemistry of metals."),
        )]
        self.query = {"citation": 1, "graph": 1, "pagerank": 1}

    def test_title_match_outranks_abstract_match_and_miss_scores_zero(self):
        bm25 = scoring.bm25f(self.query, self.docs)
        tfidf = scoring.tfidf(self.query, self.docs)
        self.assertEqual(scoring.order(bm25), [0, 1, 2])
        self.assertEqual(scoring.order(tfidf), [0, 1, 2])
        self.assertEqual(bm25[2], 0)
        self.assertEqual(tfidf[2], 0)

    def test_rrf_weights_ties_and_missing_lists(self):
        fused, scores = scoring.rrf([[0, 1, 2], [1, 0, 2]], 3)
        self.assertEqual(fused, [0, 1, 2])  # 0 and 1 tie on score; the first list's order decides
        self.assertAlmostEqual(scores[0], scores[1])
        fused, scores = scoring.rrf([[2, 0, 1]], 3, weights=[0.5], k=9)
        self.assertEqual(fused, [2, 0, 1])
        self.assertAlmostEqual(scores[2], 0.05)
        fused, scores = scoring.rrf([[0, 1], [1]], 3)  # paper 2 is absent from both lists
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(scores[2], 0)
        self.assertEqual(fused, [1, 0, 2])
        fused, _ = scoring.rrf([[2], [0, 1, 2]], 3)  # a first list that omits papers must still rank everyone
        self.assertEqual(fused, [2, 0, 1])

    def test_naive_bayes_learns_the_discriminating_term(self):
        # "graph" marks the relevant candidates; "neural" is in every candidate and carries no evidence.
        pairs = [
            ({"graph", "neural"}, ["graph", "index", "papers"], True),
            ({"graph", "neural"}, ["graph", "walk"], True),
            ({"graph", "neural"}, ["neural", "layers"], False),
            ({"graph", "neural"}, ["neural", "gradient"], False),
        ]
        model = scoring.NaiveBayesRelevance(alpha=1.0).fit(pairs)
        self.assertAlmostEqual(model._rate("graph")[0], 0.75)  # Laplace: (2 + 1) / (2 + 2)
        self.assertAlmostEqual(model._rate("graph")[1], 0.25)
        with_graph = model.log_odds({"graph"}, ["graph", "walk"])
        without_graph = model.log_odds({"graph"}, ["walk", "index"])
        self.assertGreater(with_graph, without_graph)
        # A query term never seen in training falls back to the pooled rates instead of failing.
        self.assertTrue(math.isfinite(model.log_odds({"unseen"}, ["graph"])))
        document = {"title": ["graph"], "abstract": ["walk"]}
        self.assertEqual(len(model.scores(["graph"], [document])), 1)


class MultinomialChecks(unittest.TestCase):
    def test_hand_computable(self):
        model = scoring.MultinomialNaiveBayes(alpha=1.0).fit([
            (["graph", "walk"], True), (["graph", "graph", "index"], True), (["neural", "layers"], False)])
        # relevant: graph 3, walk 1, index 1 (5 tokens over 2 documents); other: neural 1, layers 1 (2 tokens, 1 document).
        prior = math.log(2 / 1)
        self.assertEqual(model.vocabulary, 5)
        self.assertAlmostEqual(model.log_odds(["graph"]), prior + math.log(4 / 10) - math.log(1 / 7), places=12)
        self.assertAlmostEqual(model.log_odds(["neural"]), prior + math.log(1 / 10) - math.log(2 / 7), places=12)
        self.assertAlmostEqual(model.log_odds(["graph", "graph"]), prior + 2 * (math.log(4 / 10) - math.log(1 / 7)), places=12)
        # A token outside the training vocabulary, or an empty document, leaves only the prior.
        self.assertAlmostEqual(model.log_odds(["unseen"]), prior, places=12)
        self.assertAlmostEqual(model.log_odds([]), prior, places=12)

    def test_matches_sklearn_multinomial_nb(self):
        try:
            import numpy
            from sklearn.feature_extraction.text import CountVectorizer
            from sklearn.naive_bayes import MultinomialNB
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = random.Random(3)
        vocabulary = ["graph", "walk", "index", "neural", "layers", "paper", "model"]
        corpus = [[rng.choice(vocabulary) for _ in range(rng.randrange(1, 9))] for _ in range(60)]
        labels = [index % 2 == 0 for index in range(60)]
        texts = [" ".join(document) for document in corpus]
        vectorizer = CountVectorizer(token_pattern=r"[^ ]+")
        matrix = vectorizer.fit_transform(texts)
        reference = MultinomialNB(alpha=1.0).fit(matrix, numpy.array([int(label) for label in labels]))
        mine = scoring.MultinomialNaiveBayes(alpha=1.0).fit(list(zip(corpus, labels)))
        self.assertEqual(list(reference.classes_), [0, 1])
        probes = corpus + [["graph", "unseen"], ["layers", "layers", "layers"], []]
        expected = reference.predict_log_proba(vectorizer.transform([" ".join(document) for document in probes]))
        for document, row in zip(probes, expected):
            self.assertAlmostEqual(mine.log_odds(document), row[1] - row[0], places=10)


class NaiveBayesFormChecks(unittest.TestCase):
    """The four forms in benchmark.py differ only in what they are allowed to look at."""

    def setUp(self):
        self.docs = [tokenize_document(d) for d in (
            doc("a", "graph walk", "index papers"), doc("b", "graph", "quantum layers"), doc("c", "walk", "index graph papers"))]
        self.terms = ["graph", "walk"]
        self.fitted = {
            model: benchmark.nb_fit(model, [
                benchmark.nb_sample(model, self.terms, benchmark.document_words(t), index != 1)
                for index, t in enumerate(self.docs)])
            for model in benchmark.NB_MODELS}

    def test_bag_of_words_form_ignores_the_query(self):
        first = benchmark.nb_scores("multinomial", self.fitted["multinomial"], ["graph"], self.docs)
        second = benchmark.nb_scores("multinomial", self.fitted["multinomial"], ["quantum"], self.docs)
        self.assertEqual(first, second)

    def test_query_aware_forms_ignore_words_outside_the_query(self):
        changed = [dict(t) for t in self.docs]
        changed[0]["abstract"] = ["zzz"] * 5  # only non-query words differ
        for model in ("bernoulli", "bernoulli_matches", "multinomial_query"):
            self.assertEqual(benchmark.nb_scores(model, self.fitted[model], self.terms, self.docs),
                             benchmark.nb_scores(model, self.fitted[model], self.terms, changed), model)

    def test_multinomial_counts_repeats_while_bernoulli_does_not(self):
        twice = [tokenize_document(d) for d in (doc("a", "graph graph walk", "graph"), doc("b", "graph walk", "layers layers"))]
        self.assertEqual(benchmark.nb_scores("bernoulli", self.fitted["bernoulli"], self.terms, twice)[0:1],
                         benchmark.nb_scores("bernoulli", self.fitted["bernoulli"], self.terms, twice)[1:2])
        self.assertNotEqual(benchmark.nb_scores("multinomial_query", self.fitted["multinomial_query"], self.terms, twice)[0],
                            benchmark.nb_scores("multinomial_query", self.fitted["multinomial_query"], self.terms, twice)[1])


class RouteChecks(unittest.TestCase):
    def test_keep_order_is_the_upstream_filter(self):
        self.assertEqual(routes.keep_order([0, 1, 2, 3, 4], [1, 3]), [1, 3, 0, 2, 4])

    def test_hybrid_keeps_a_dropped_leader_ahead_of_a_low_kept_paper(self):
        # RRF must soften the LLM: rank 1 in statistics that the LLM dropped still beats a kept rank 20.
        order = routes.hybrid(list(range(30)), list(range(20)), list(range(1, 20)), 30)
        self.assertEqual(order[:2], [1, 2])
        self.assertLess(order.index(0), order.index(19))

    def test_hybrid_without_llm_is_the_statistical_order(self):
        stat = [3, 1, 0, 2]
        self.assertEqual(routes.hybrid(stat, [], [], 4), stat)

    def test_add_list_fuses_only_with_a_positive_weight(self):
        ranks = {"stat": [0, 1, 2]}
        routes.add_list(ranks, "nb", [2, 1, 0], 0)
        self.assertEqual(ranks, {"stat": [0, 1, 2], "nb": [2, 1, 0]})
        routes.add_list(ranks, "nb", [2, 1, 0], 0.2)
        self.assertEqual(ranks["stat_nb"], [0, 1, 2])  # too light to overturn the statistical order
        routes.add_list(ranks, "strong", [2, 1, 0], 5.0)
        self.assertEqual(ranks["stat_strong"], [2, 1, 0])
        self.assertEqual(ranks["stat"], [0, 1, 2])  # the base order itself is never modified

    def test_ranking_json_counts_calls_and_covers_every_paper_once(self):
        docs = [doc(str(i), f"paper {i}") for i in range(45)]
        payload = routes.ranking_json("topic", docs, list(range(45)), list(range(40)), list(range(5)))
        self.assertEqual(payload["llm_calls"], 2)  # ceil(40 / 20)
        ids = [row["id"] for row in payload["ranking"]]
        self.assertEqual(sorted(ids, key=int), [str(i) for i in range(45)])
        self.assertEqual([row["rank"] for row in payload["ranking"]], list(range(1, 46)))
        self.assertEqual(payload["ranking"][0]["llm_kept"], True)
        self.assertEqual(payload["ranking"][-1]["llm_judged"], False)
        self.assertEqual(routes.ranking_json("topic", docs, list(range(45)))["llm_calls"], 0)

    def test_statistical_lanes_agree_on_an_obvious_pool(self):
        docs = [tokenize_document(d) for d in (
            doc("x", "Citation graph pagerank"), doc("y", "Quantum chemistry"), doc("z", "Graph neural networks for pagerank"))]
        ranks = routes.statistical("pagerank on a citation graph", docs)
        self.assertEqual(set(ranks), {"bm25", "tfidf", "stat"})
        for lane in ("bm25", "tfidf", "stat"):
            self.assertEqual(ranks[lane][0], 0, lane)


class JudgeChecks(unittest.TestCase):
    def test_prompt_layout_is_upstream_s(self):
        docs = [doc("a", "Title 0", "A" * 1500)]
        prompt = llm_judge.user_prompt("topic", docs)
        self.assertEqual(prompt, "用户研究主题：topic\n\n以下是候选论文的标题和摘要：\n\n[0] Title 0\n    " + "A" * 1000)
        self.assertEqual(llm_judge.messages("topic", docs)[0]["content"], llm_judge.SYSTEM_PROMPT)

    def test_parse_keep_follows_the_upstream_regex(self):
        self.assertEqual(llm_judge.parse_keep("[0, 3, 17]", 20), [0, 3, 17])
        self.assertEqual(llm_judge.parse_keep("结果：[0, 2, 99] 谢谢", 5), [0, 2])  # out-of-range dropped
        self.assertIsNone(llm_judge.parse_keep("no array here", 5))
        self.assertIsNone(llm_judge.parse_keep("[0,, 1]", 5))  # matched by the regex, rejected by json
        self.assertEqual(llm_judge.parse_keep("[0, [1]]", 5), [1])  # the regex takes the first inner bracket, as upstream's does
        self.assertEqual(llm_judge.parse_keep("[]", 5), [])

    def test_plan_batches_the_pool_in_source_order_then_the_cascade(self):
        docs = [doc(str(i), f"t{i}") for i in range(45)]
        batches = llm_judge.plan("topic", docs, [44, 0, 1, 2])
        self.assertEqual([b["kind"] for b in batches], ["pure"] * 3 + ["cascade"])
        self.assertEqual([len(b["indices"]) for b in batches], [20, 20, 5, 4])
        self.assertEqual(batches[-1]["indices"], [44, 0, 1, 2])
        again = llm_judge.plan("topic", docs, [44, 0, 1, 2])
        self.assertEqual([b["uid"] for b in again], [b["uid"] for b in batches])  # cache key is content only
        other = llm_judge.plan("another topic", docs, [44, 0, 1, 2])
        self.assertNotEqual(other[0]["uid"], batches[0]["uid"])

    def test_emit_and_ingest_round_trip(self):
        import tempfile
        paths = llm_judge.WORK, llm_judge.TASKS, llm_judge.ANSWERS, llm_judge.JUDGMENTS
        try:
            with tempfile.TemporaryDirectory() as tmp:
                llm_judge.WORK = Path(tmp)
                llm_judge.TASKS = Path(tmp) / "tasks"
                llm_judge.ANSWERS = Path(tmp) / "answers"
                llm_judge.JUDGMENTS = Path(tmp) / "judgments.json"
                docs = [doc(str(i), f"t{i}", "abstract text") for i in range(25)]
                plans = [("q1", llm_judge.plan("topic", docs, [24, 0]))]
                cache = llm_judge.load()
                self.assertEqual(len(llm_judge.emit(plans, cache)), 1)
                self.assertFalse((llm_judge.ANSWERS / "q1.txt").exists())
                (llm_judge.ANSWERS / "q1.txt").write_text("b01\t[0, 2]\nb02\t[]\nb03\t[1]\n", encoding="utf-8")
                stored, problems = llm_judge.ingest(plans, cache, llm_judge.AGENT_JUDGE)
                self.assertEqual((len(stored), problems), (3, []))
                pure, cascade = plans[0][1][0], plans[0][1][2]
                self.assertEqual(cache["batches"][pure["uid"]]["keep"], [0, 2])
                self.assertEqual(cache["batches"][cascade["uid"]]["keep"], [1])
                self.assertEqual(llm_judge.emit(plans, cache), [])  # nothing left to ask
                (llm_judge.ANSWERS / "q1.txt").write_text("b01\t[0, 2]\nb02\t[]\nb03\tnot json\n", encoding="utf-8")
                stored, problems = llm_judge.ingest(plans, cache, llm_judge.AGENT_JUDGE)
                self.assertEqual(len(problems), 1)
        finally:
            llm_judge.WORK, llm_judge.TASKS, llm_judge.ANSWERS, llm_judge.JUDGMENTS = paths


class MetricChecks(unittest.TestCase):
    def test_matches_the_original_metric_implementation(self):
        rng = random.Random(7)
        for _ in range(300):
            grades = [rng.randrange(4) for _ in range(rng.randrange(6, 40))]
            ranking = list(range(len(grades)))
            rng.shuffle(ranking)
            mine, theirs = benchmark.evaluate(ranking, grades), original_metrics(ranking, grades)
            for key in ("ndcg5", "p5", "hits5"):
                self.assertAlmostEqual(mine[key], theirs[key], places=12)

    def test_known_values(self):
        evaluate = benchmark.evaluate
        self.assertEqual(evaluate([0, 1, 2, 3, 4], [3, 2, 1, 0, 0]),
                         {"ndcg5": 1.0, "p5": 0.4, "hits5": 2, "recall20": 1.0, "mrr": 1.0})
        # 25 candidates, the two relevant ones pushed to the end: nothing relevant in the first 20.
        grades = [3, 2] + [0] * 23
        worst = evaluate(list(range(2, 25)) + [0, 1], grades)
        self.assertEqual((worst["ndcg5"], worst["hits5"], worst["recall20"]), (0.0, 0, 0.0))
        self.assertAlmostEqual(worst["mrr"], 1 / 24)


class DeterminismChecks(unittest.TestCase):
    def test_scores_do_not_depend_on_the_hash_seed(self):
        # Equal feature patterns must tie exactly, so no float sum may follow set iteration order.
        code = """
import json, sys
sys.path.insert(0, sys.argv[1])
from rerank import routes, scoring
from rerank.tokenize import tokenize_document
words = ["a", "b", "c", "d", "e", "f", "g", "h"]
docs = [tokenize_document({"id": str(i), "title": "graph neural networks " + w, "abstract": "we propose models " + w}) for i, w in enumerate(words)]
flat = [d["title"] * 2 + d["abstract"] for d in docs]
labels = [i % 2 == 0 for i in range(len(docs))]
ranks = routes.statistical("graph neural models", docs)
bernoulli = scoring.NaiveBayesRelevance().fit([({"graph", "models"}, t, y) for t, y in zip(flat, labels)])
multinomial = scoring.MultinomialNaiveBayes().fit(list(zip(flat, labels)))
routes.add_list(ranks, "nb", scoring.order(bernoulli.scores(["graph", "models"], docs)), 0.2)
routes.add_list(ranks, "multi", scoring.order(multinomial.scores(flat)), 0.2)
print(json.dumps(ranks))
"""
        out = []
        for seed in ("1", "2", "3"):
            result = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True,
                                    env={**os.environ, "PYTHONHASHSEED": seed})
            self.assertEqual(result.returncode, 0, result.stderr)
            out.append(result.stdout.strip())
        self.assertEqual(out[0], out[1])
        self.assertEqual(out[1], out[2])
        self.assertIn("stat_nb", out[0])
        self.assertIn("stat_multi", out[0])


if __name__ == "__main__":
    unittest.main()
