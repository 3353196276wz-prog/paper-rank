"""jieba tokenization shared by every rerank route.

Independent of ranker.words: the original system splits on [a-z0-9]+ with a 60-word stop list,
this module routes all text through jieba so Chinese topics get dictionary segmentation and
English abstracts still fall out as whole words.
"""
import logging
import re

import jieba

# 0.42.1 calls it setLogLevel, later releases set_logging_level; either way hide the dictionary build log.
_quiet = getattr(jieba, "set_logging_level", None) or getattr(jieba, "setLogLevel", None)
if _quiet:
    _quiet(logging.ERROR)

_HAN = re.compile(r"[\u4e00-\u9fff]")
_TOKEN = re.compile(r"[0-9a-z\u4e00-\u9fff]+$")

# NLTK's English stop list, spelled the way jieba emits it ("you're" -> "you", "re").
ENGLISH = frozenset("""a about above after again against ain all am an and any are aren as at be before being
    below between both but by can could couldn d did didn do does doesn doing don down during each few
    for from further had hadn has hasn have haven having he her here hers herself him himself his how
    i if in into is isn it its itself just ll m me might mightn more most must mustn my myself needn
    no nor not now o of off on once only or other our ours ourselves out over own re s same shan
    she should shouldn so some such t than that the their theirs them themselves then there these
    they this those through to too under until up ve very was wasn we were weren what when where
    which while who whom why will with won wouldn y you your yours yourself yourselves""".split())
CHINESE = frozenset("""的 了 在 是 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看
    好 自己 这 那 他 她 它 我们 你们 他们 以及 与 或 等 中 对 为 以 于 被 把 从 向 而 但 并 如
    更 其 此 该 每 哪 什么 怎么 如何 可以 能够 通过 使用 基于 提出 进行 给 让 还 个 年 月 日
    之 其 所 及 嘛 吗 呢 吧 啊 呀""".split())
STOP = ENGLISH | CHINESE


def keep(token):
    """Drop stop words and single letters; keep single Chinese characters, which are often content words."""
    return token not in STOP and (len(token) > 1 or bool(_HAN.match(token)))


def tokenize(text):
    """Lower-cased jieba tokens (precise mode with HMM) after stop-word removal."""
    tokens = []
    for token in jieba.lcut((text or "").lower()):
        if _TOKEN.fullmatch(token) and keep(token):
            tokens.append(token)
    return tokens


def tokenize_document(document):
    """Tokenize the two fields the statistical routes score; title weight is applied by scoring.py."""
    return {
        "title": [t for t in tokenize(document.get("title"))],
        "abstract": [t for t in tokenize(document.get("abstract"))],
    }
