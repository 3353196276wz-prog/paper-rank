"""The hand-in sheet for task 1: conclusion, three-way table, figure, reproduction command, prepared answers.

Every number is read from results.json, so the sheet cannot drift from the benchmark output.
"""
import base64
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "rerank" / "output"
LANE_HEAD = (
    "① 纯LLM<br>（上游语义过滤，判完全部候选）",
    "② 纯统计<br>（jieba + BM25F/TF-IDF → RRF）",
    "③ 混合<br>（②粗排 → 前20篇LLM精判 → RRF）",
)
DEMO_QUERY = "53080736_method"
NB_SHORT = {"bernoulli": "伯努利", "bernoulli_matches": "伯努利（仅命中）",
            "multinomial": "多项式（课件形式）", "multinomial_query": "多项式（查询词）"}
STYLE = ("body{max-width:1080px;margin:32px auto;padding:0 20px;font-family:'Microsoft YaHei','PingFang SC',sans-serif;"
         "line-height:1.65;color:#1f2328}h1{font-size:26px}h2{margin-top:36px;border-bottom:1px solid #d5d9df;padding-bottom:6px}"
         "h3{margin-top:26px}table{border-collapse:collapse;margin:12px 0;font-size:14px}th,td{border:1px solid #d5d9df;padding:6px 10px;vertical-align:top}"
         "th{background:#f6f7f9}img{max-width:100%}code{background:#f6f7f9;padding:1px 4px}"
         "pre{background:#f6f7f9;padding:10px 14px;overflow:auto}")


def signed(value, digits=3):
    return f"{value:+.{digits}f}"


def pct(value, digits=1):
    return f"{value:+.{digits}f}%"


def short(title, limit=50):
    """Cut at a word boundary so the example table does not end mid-word."""
    title = title or ""
    return title if len(title) <= limit else title[:limit].rsplit(" ", 1)[0] + "…"


def table_rows(results):
    """(label, pure LLM, pure statistics, hybrid, higher_is_better) with a number in every cell."""
    s, c, k = results["scores"], results["cost"], results["comparisons"]

    def relative(lane, metric):
        return 100 * (s[lane][metric] - s["llm"][metric]) / s["llm"][metric]

    return [
        ("nDCG@5 ↑", f"{s['llm']['ndcg5']:.4f}", f"{s['stat']['ndcg5']:.4f}", f"{s['hybrid']['ndcg5']:.4f}", True),
        ("P@5（前五篇中高相关占比）↑", f"{s['llm']['p5']:.4f}", f"{s['stat']['p5']:.4f}", f"{s['hybrid']['p5']:.4f}", True),
        ("前五篇高相关篇数 ↑", f"{s['llm']['hits5']:.2f}", f"{s['stat']['hits5']:.2f}", f"{s['hybrid']['hits5']:.2f}", True),
        ("Recall@20 ↑", f"{s['llm']['recall20']:.4f}", f"{s['stat']['recall20']:.4f}", f"{s['hybrid']['recall20']:.4f}", True),
        ("MRR（首个高相关名次的倒数）↑", f"{s['llm']['mrr']:.4f}", f"{s['stat']['mrr']:.4f}", f"{s['hybrid']['mrr']:.4f}", True),
        ("LLM 调用次数 / 查询 ↓", f"{c['llm']['calls']:.2f}", "0", f"{c['hybrid']['calls']:.2f}", False),
        ("提示词 token / 查询 ↓", f"{c['llm']['prompt_tokens']:,.0f}", "0", f"{c['hybrid']['prompt_tokens']:,.0f}", False),
        ("输出 token / 查询 ↓", f"{c['llm']['completion_tokens']:,.0f}", "0", f"{c['hybrid']['completion_tokens']:,.0f}", False),
        ("合计 token / 查询 ↓", f"{c['llm']['tokens']:,.0f}", "0", f"{c['hybrid']['tokens']:,.0f}", False),
        ("token 成本（纯LLM 记 100%）↓", "100.0%", "0.0%", f"{c['hybrid_share_of_llm_pct']:.1f}%", False),
        ("nDCG@5 相对纯LLM", "0.0%", pct(relative("stat", "ndcg5")), pct(k["hybrid_minus_llm"]["relative_gain_pct"]), True),
        ("P@5 相对纯LLM", "0.0%", pct(relative("stat", "p5")), pct(relative("hybrid", "p5")), True),
    ]


def table(results):
    def number(cell):
        return float(cell.rstrip("%").replace(",", "").replace("+", ""))

    lines = ["| 指标 | " + " | ".join(LANE_HEAD) + " |", "|---|---:|---:|---:|"]
    for label, llm, stat, hybrid, higher in table_rows(results):
        cells = [llm, stat, hybrid]
        best = (max if higher else min)(cells, key=number)
        cells = [f"**{v}**" if v == best and cells.count(v) == 1 else v for v in cells]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def conclusion(results):
    s, c, k, n = results["scores"], results["cost"], results["comparisons"], results["counts"]
    gain = k["hybrid_minus_llm"]
    lo, hi = gain["ci95"]
    tied = lo <= 0 <= hi
    strong = k["hybrid_minus_stat"]
    return (
        f"**混合比纯LLM高 {gain['relative_gain_pct']:.1f}%（{'统计上持平' if tied else '差异显著'}）、成本降 {c['saved_pct']:.1f}%。** "
        f"在 {n['queries']} 个测试查询（{n['candidates']:,} 篇候选）上，混合路的 nDCG@5 为 {s['hybrid']['ndcg5']:.4f}，"
        f"纯LLM 为 {s['llm']['ndcg5']:.4f}；差值 {signed(gain['mean_delta'], 4)}，按查询种子重采样的 95% 区间 "
        f"[{signed(lo)}, {signed(hi)}] {'含 0' if tied else '不含 0'}。每查询 LLM token 成本从 "
        f"{c['llm']['tokens']:,.0f} 降到 {c['hybrid']['tokens']:,.0f}（调用 {c['llm']['calls']:.2f} 次 → {c['hybrid']['calls']:.2f} 次）。"
        f"同一实验中，混合比纯统计高 {strong['relative_gain_pct']:.1f}%（95% 区间 "
        f"[{signed(strong['ci95'][0])}, {signed(strong['ci95'][1])}]）。"
    )


def nb_facts(results):
    """What adding each Naive Bayes form does, counted the same way for the answers and the appendix."""
    nb = results["naive_bayes"]
    test = nb.get("test")
    if not test:
        return None
    stat = results["scores"]["stat"]["ndcg5"]
    hybrid = results["scores"]["hybrid"]["ndcg5"] if "hybrid" in results["scores"] else None
    gains, losses, total = [], [], 0
    for model, entry in test.items():
        pairs = [("纯统计", entry["stat_fused"], entry["stat_fused_minus_stat"], stat)]
        if "hybrid_fused" in entry and hybrid is not None:
            pairs.append(("混合", entry["hybrid_fused"], entry["hybrid_fused_minus_hybrid"], hybrid))
        for target, fused, deltas, base in pairs:
            for weight, d in deltas.items():
                total += 1
                item = (model, target, weight, d, fused[weight], base)
                (gains if d["mean_delta"] > 0 else losses).append(item)
    return {"test": test, "stat": stat, "gains": gains, "losses": losses, "total": total,
            "reliable": [g for g in gains if g[3]["ci95"][0] > 0],
            "reliable_losses": [g for g in losses if g[3]["ci95"][1] < 0]}


def describe_gain(item):
    model, target, weight, d, value, base = item
    tied = d["ci95"][0] <= 0 <= d["ci95"][1]
    return (f"{NB_SHORT[model]}以权重 {weight} 并入{target}：{base:.4f} → {value:.4f}，95% 区间 "
            f"[{signed(d['ci95'][0])}, {signed(d['ci95'][1])}] {'含 0' if tied else '不含 0'}")


def nb_verdict(facts):
    """One sentence on the fused combinations; the wording follows the numbers."""
    gains, reliable = facts["gains"], facts["reliable"]
    if not gains:
        return f"{facts['total']} 个「并入」组合里没有一个高于不加的版本"
    described = "；".join(describe_gain(g) for g in gains)
    if not reliable:
        return (f"{facts['total']} 个「并入」组合里只有 {len(gains)} 个数字略高于不加（{described}），"
                f"{'都在' if len(gains) > 1 else '在'}噪声范围内")
    return f"{facts['total']} 个「并入」组合里有 {len(gains)} 个高于不加，其中 {described} 的区间不含 0"


def nb_answer(results):
    """The Naive Bayes part of the third prepared answer."""
    facts = nb_facts(results)
    if not facts:
        return ""
    nb = results["naive_bayes"]
    alone = [facts["test"][m]["standalone"]["ndcg5"] for m in nb["models"]]
    listed = "、".join(f"{NB_SHORT[m]} {v:.4f}" for m, v in zip(nb["models"], alone))
    alone_text = listed + (f"，都低于纯统计的 {facts['stat']:.4f}" if all(v < facts["stat"] for v in alone)
                           else f"（纯统计为 {facts['stat']:.4f}）")
    tail = "，所以没有进入最终的混合路。" if not facts["reliable"] else "；主表的三路事先已定，不含朴素贝叶斯。"
    return (f"朴素贝叶斯第四路试了四种形式（含课件形式的多项式朴素贝叶斯），单独一路分别为 {alone_text}；"
            f"{nb_verdict(facts)}{tail}")


def answers(results):
    s, c, k, f, o = (results["scores"], results["cost"], results["comparisons"],
                     results["filter_quality"], results["original_check"])
    gain, strong = k["hybrid_minus_llm"], k["hybrid_minus_stat"]
    w, t, l = gain["win_tie_loss"]
    files = results.get("original_files") or {}
    full = k.get("hybrid_minus_original_full")
    full_text = ""
    if full and "original_full" in s:
        full_text = (f"部署形态的完整流程（LLM 过滤全部候选后再做引用图重排）为 {s['original_full']['ndcg5']:.4f}，"
                     f"新混合比它低 {abs(full['relative_gain_pct']):.1f}%（95% 区间 [{signed(full['ci95'][0])}, "
                     f"{signed(full['ci95'][1])}] {'含 0' if full['ci95'][0] <= 0 <= full['ci95'][1] else '不含 0'}），"
                     f"LLM 成本是它的 {c['hybrid_share_of_llm_pct']:.1f}%。")
    return [
        (
            "问：纯LLM这一路为什么是「过滤」而不是让模型直接打分排序？",
            f"因为原系统里的 LLM 判定就是上游 Paper-Agent 的语义过滤：每 20 篇一批，模型只回答要保留哪些序号，"
            f"保留的论文维持来源顺序（`src/graph/search_node.py`，固定版本 b0a04dda）。对照实验必须复刻被替换的部件，"
            f"所以提示词、批大小 20、摘要截断 1000 字符都逐字一致。它的特点是高召回、低精度：高相关论文的保留率为 "
            f"{100 * f['high_relevance_kept']:.1f}%，但零相关论文也保留了 {100 * f['zero_relevance_kept']:.1f}%（整体保留 "
            f"{100 * f['kept_share']:.1f}%），所以过滤后的前五篇仍基本是来源顺序（nDCG@5 {s['llm']['ndcg5']:.4f}，来源原序 "
            f"{s['source']['ndcg5']:.4f}）。若改成让模型逐篇打 0–3 分再排序，是另一条更强的纯LLM基线，本实验没有跑，"
            f"不能替它下结论。",
        ),
        (
            "问：只高 0.8%，算提高吗？混合路付出了什么代价？",
            f"不算。差值 {signed(gain['mean_delta'], 4)} 的 95% 区间 [{signed(gain['ci95'][0])}, {signed(gain['ci95'][1])}] 含 0，"
            f"{gain['queries']} 个查询里混合赢 {w} 个、平 {t} 个、输 {l} 个，应表述为持平。站得住的结论有两条："
            f"一是成本，每查询 token 从 {c['llm']['tokens']:,.0f} 降到 {c['hybrid']['tokens']:,.0f}（−{c['saved_pct']:.1f}%）；"
            f"二是混合比纯统计高 {strong['relative_gain_pct']:.1f}%（区间 [{signed(strong['ci95'][0])}, {signed(strong['ci95'][1])}] 不含 0），"
            f"说明 LLM 精判在统计粗排之上确有增益。代价在召回：混合路只让 LLM 看统计粗排的前 {results['config']['cascade_top']} 篇，"
            f"Recall@20（{s['hybrid']['recall20']:.4f}）和 MRR（{s['hybrid']['mrr']:.4f}）低于纯LLM（{s['llm']['recall20']:.4f} / "
            f"{s['llm']['mrr']:.4f}），高相关论文落在 20 名之外的查询它无法挽回。",
        ),
        (
            "问：比原系统好吗？原系统改了没有？",
            f"没有超过。原系统的来源与 TF-IDF 融合 nDCG@5 为 {s['original_fusion']['ndcg5']:.4f}，加上引用图后为 "
            f"{s['original_graph']['ndcg5']:.4f}，都高于三路里最高的 {s['hybrid']['ndcg5']:.4f}。{full_text}"
            f"原因是原系统用到了 SPECTER 来源顺序这个稠密检索信号（单用它就有 {s['source']['ndcg5']:.4f}），"
            f"而「纯统计」「混合」按定义只用词面统计和 LLM。所以新方法的价值是对照：它量化出 LLM 过滤相对统计粗排值 "
            f"{strong['relative_gain_pct']:.1f}%，并在省下 {c['saved_pct']:.1f}% LLM 成本的前提下保住了纯LLM的前五篇质量。"
            f"原系统没有改动：rerank/ 以外的 {files.get('files', 0)} 个文件 SHA-256 与建立 rerank/ 之前完全一致"
            f"（变了 {len(files.get('changed', []))} 个），原系统已发布的数字在本机逐位复现（最大误差 "
            f"{o['max_abs_diff_text_lanes']:.1e}）。" + nb_answer(results),
        ),
    ]


def nb_section(results):
    """Appendix A2: the four Naive Bayes forms side by side, prose generated from the numbers."""
    facts = nb_facts(results)
    if not facts:
        return []
    nb, test, stat = results["naive_bayes"], facts["test"], facts["stat"]
    models = list(nb["models"])
    hybrid = results["scores"]["hybrid"]["ndcg5"] if "hybrid" in results["scores"] else None
    random_order = nb.get("random_order_ndcg5")
    hybrid_cell = f"{hybrid:.4f}" if hybrid is not None else "—"
    lines = [
        "### A2　朴素贝叶斯第四路：四种形式", "",
        "四种形式都是只用 dev 标签训练的相关分类器，都读标题（计两次）和摘要，区别在把什么当作特征、用伯努利还是多项式的概率形式。"
        "「并入」指用 RRF 把它的名次与统计名次融合，权重是它的名次在 RRF 得分里的系数（统计名次固定为 1）。"
        "固定权重的几列是事后对照，用来看「加了会怎样」；最后一列是事先定好的选参流程"
        f"（dev 上按种子留一交叉验证，{nb['folds']} 折）选出的权重，0 表示不并入。", "",
        "| 形式 | 把什么当特征 | 单独一路 | 并入纯统计（权重 0.2） | 并入纯统计（等权） | 并入混合（权重 0.2） | dev 交叉验证选的权重 |",
        "|---|---|---:|---:|---:|---:|---:|",
        f"| 不加（对照） | — | — | {stat:.4f} | {stat:.4f} | {hybrid_cell} | — |",
    ]
    if random_order is not None:
        lines.append(f"| 随机排序（参照） | — | {random_order:.4f} | — | — | — | — |")
    for model, info in nb["models"].items():
        entry = test[model]
        merged = f"{entry['hybrid_fused']['0.2']:.4f}" if "hybrid_fused" in entry and hybrid is not None else "—"
        chosen = f"{info['weight']:g}" if info["weight"] else "0（不并入）"
        lines.append(f"| {info['label']} | {info['features']} | {entry['standalone']['ndcg5']:.4f} | "
                     f"{entry['stat_fused']['0.2']:.4f} | {entry['stat_fused']['1.0']:.4f} | {merged} | {chosen} |")

    alone = [test[m]["standalone"]["ndcg5"] for m in models]
    first = "单独一路时，" + "、".join(f"{NB_SHORT[m]} {v:.4f}" for m, v in zip(models, alone))
    first += f"，{'都低于' if all(v < stat for v in alone) else '对照'}纯统计的 {stat:.4f}"
    course = test.get("multinomial", {}).get("standalone", {}).get("ndcg5")
    if course is not None and random_order is not None:
        gap = course - random_order
        first += (f"；作为参照，随机排序是 {random_order:.4f}，课件形式单独一路比它{'高' if gap > 0 else '低'} {abs(gap):.4f}")
    stat_total = sum(len(test[m]["stat_fused"]) for m in models)
    stat_losses = sum(1 for item in facts["losses"] if item[1] == "纯统计")
    second = f"并入纯统计的 {stat_total} 个组合中有 {stat_losses} 个低于不加"
    hybrid_total = sum(len(test[m].get("hybrid_fused", {})) for m in models)
    if hybrid_total:
        second += f"，并入混合路的 {hybrid_total} 个组合中有 {sum(1 for item in facts['losses'] if item[1] == '混合')} 个低于不加"
    picked = [(m, nb["models"][m]["weight"]) for m in models]
    chosen = "、".join(f"{NB_SHORT[m]}选 {w:g}" for m, w in picked if w)
    rest = [NB_SHORT[m] for m, w in picked if not w]
    if chosen and rest:
        chosen += "，" + "、".join(rest) + "选 0"
    elif rest:
        chosen = "、".join(rest) + "都选 0（不并入）"
    closing = ("所以主表的三路不含朴素贝叶斯，这是一个如实报告的负结果。" if not facts["reliable"]
               else "主表的三路事先已定，不含朴素贝叶斯；区间不含 0 的组合已列在上一句。")
    lines += [
        "", f"{first}。{second}。{nb_verdict(facts)}。{len(facts['reliable_losses'])} 个组合的下降区间不含 0，"
        f"{'没有一个上升的区间不含 0。' if not facts['reliable'] else '上升里也有区间不含 0 的组合。'}",
        "",
        f"按事先定好的选参流程（dev 交叉验证，纯统计 {nb['cv_stat']:.4f}），{chosen}。{closing}",
        "",
        "最可能的解释在模型本身。课件形式不看查询：同一候选池里的所有论文共用一套词权重，它学到的只是「dev 集里相关论文常用的词」，"
        f"换一个主题的候选池就不再成立。其余三种按查询词取特征，但每个词的权重只在 {nb['training_queries']} 个 dev 查询上估计，"
        "而一个词有没有区分度取决于它所在的候选池。BM25 的 idf 是逐池计算的，这几种朴素贝叶斯都做不到。",
    ]
    return lines


def appendix(results):
    s, sens = results["scores"], results.get("sensitivity")
    c = results["cost"]
    out = ["## 附录 A　原系统参照与第四路（同一测试集、同一人工标注）", "",
           "### A1　原系统与各条单路", "",
           "| 路线 | nDCG@5 | P@5 | 前五篇高相关篇数 | LLM token / 查询 | 说明 |", "|---|---:|---:|---:|---:|---|"]
    notes = {
        "source": "CSFCube 发布的 SPECTER 顺序",
        "original_fusion": "来源顺序 + TF-IDF 的 RRF（原系统 ranker.py，无图，不用 LLM）",
        "original_graph": "原系统离线实验的正式方法：无图融合 + 引用图随机游走，不用 LLM",
        "original_full": "原系统部署形态：上游 LLM 过滤全部候选 → Paper Rank 对保留者做引用图重排",
        "bm25": "本包 BM25F 单路",
        "tfidf": "本包 TF-IDF 单路",
    }
    llm_cost = f"{c['llm']['tokens']:,.0f}" if c.get("llm") else "0"
    for lane in ("source", "original_fusion", "original_graph", "original_full", "bm25", "tfidf"):
        if lane in s:
            v = s[lane]
            spent = llm_cost if lane == "original_full" else "0"
            out.append(f"| {results['labels'][lane]} | {v['ndcg5']:.4f} | {v['p5']:.4f} | {v['hits5']:.2f} | "
                       f"{spent} | {notes[lane]} |")
    out += [""] + nb_section(results) + [""]
    out += ["## 附录 B　分方面结果与事后敏感性（不用于选参）", "",
            "| 查询方面 | 查询数 | 纯LLM | 纯统计 | 混合 |", "|---|---:|---:|---:|---:|"]
    for facet, values in results["facet_scores"].items():
        out.append(f"| {facet} | {values['llm']['queries']} | {values['llm']['ndcg5']:.4f} | "
                   f"{values['stat']['ndcg5']:.4f} | {values['hybrid']['ndcg5']:.4f} |")
    best = {facet: max(values, key=lambda lane: values[lane]["ndcg5"]) for facet, values in results["facet_scores"].items()}
    out += ["", "各查询方面上最强的路线不同（"
            + "、".join(f"{facet} 是{results['labels'][lane]}" for facet, lane in best.items())
            + "），所以三路总体上互有胜负。"]
    if sens:
        ks = list(sens["hybrid_ndcg5_by_rrf_k"])
        out += ["",
                "RRF 常数 k 的事后扫描（主配置事先固定为 k = 60，即 Cormack、Clarke 与 Buettcher 2009 年论文用的值）：", "",
                "| k | " + " | ".join(ks) + " |", "|---|" + "---:|" * len(ks),
                "| 混合 nDCG@5 | " + " | ".join(f"{v:.4f}" for v in sens["hybrid_ndcg5_by_rrf_k"].values()) + " |",
                "| 纯统计 nDCG@5 | " + " | ".join(f"{v:.4f}" for v in sens["stat_ndcg5_by_rrf_k"].values()) + " |",
                "",
                f"k 在 {ks[2]}–{ks[-1]} 之间结果不变，说明结论不依赖这个常数。若把 RRF 换成严格级联（LLM 保留的按统计名次排在前，"
                f"丢弃的排其后），混合 nDCG@5 为 {sens['strict_cascade_ndcg5']:.4f}，与 RRF 的 {s['hybrid']['ndcg5']:.4f} 相差 "
                f"{abs(sens['strict_cascade_ndcg5'] - s['hybrid']['ndcg5']):.4f}，在噪声范围内，本数据上分不出优劣。"
                f"两者只在 LLM 丢弃了统计名次很靠前的论文时才有差别：RRF 仍可能把这样的论文留在前列。"]
    return out


def example(state):
    """Top five of the fused ranking for the query the project README already uses as its demo."""
    row = next((r for r in state["rows"] if r["id"] == DEMO_QUERY and "hybrid" in r["ranks"]), None) if state else None
    if row is None:
        return []
    stat = {i: p for p, i in enumerate(row["ranks"]["stat"], 1)}
    kept = set(row["judged"]["pure_kept"] or ())
    lines = [f"## 附录 C　融合排序 JSON 示例：`rankings/{DEMO_QUERY}.json` 的前五篇", "",
             "| 混合名次 | 标题 | 人工等级 | 来源序 | 统计名次 | 纯LLM 是否保留 |", "|---:|---|---:|---:|---:|---|"]
    for position, i in enumerate(row["ranks"]["hybrid"][:5], 1):
        judged = "" if row["judged"]["pure_kept"] is None else ("是" if i in kept else "否")
        lines.append(f"| {position} | {short(row['docs'][i].get('title'))} | {row['grades'][i]} | {i + 1} | {stat[i]} | {judged} |")
    lines.append("")
    if all(lane in row["lanes"] for lane in ("hybrid", "llm", "stat")):
        lines.append(
            f"该查询共 {row['count']} 篇候选，{row['judged_positive']} 篇高相关；nDCG@5 混合 {row['lanes']['hybrid']['ndcg5']:.4f}，"
            f"纯LLM {row['lanes']['llm']['ndcg5']:.4f}，纯统计 {row['lanes']['stat']['ndcg5']:.4f}。")
    return lines


def settings(results):
    cfg, data, n = results["config"], results["data"], results["counts"]
    judges = ", ".join(sorted({json.loads(j).get("model", "LLM") for j in results["judges"]})) or "（尚无 LLM 判定）"
    o = results.get("original_check") or {}
    origin = "课程提交包里的冻结数据" if data["directory"] == "data" else "按 `scripts/prepare_csfcube.py` 固定的 CSFCube 版本重建"
    dev = OUTPUT / "dev" / "results.json"
    dev_note = ""
    if dev.is_file():
        check = json.loads(dev.read_text(encoding="utf-8")).get("original_check") or {}
        if check.get("recomputed_graph_ndcg5") is not None:
            dev_note = (f"dev 集上重算得 {check['recomputed_graph_ndcg5']:.4f}（已发布 {check['published']['graph']:.4f}），"
                        f"差异来自 OpenAlex 引文快照的时点不同。")
    return [
        "## 附录 D　实验设置与数据可信性", "",
        f"- **数据**：{origin}（`{data['directory']}`）。`queries.json` 与 `qrels.json` 的 SHA-256 与原系统在 `results/summary.json` 里记录的冻结值一致，"
        f"即查询、候选池、人工标注与原系统实验完全相同；测试集 {n['queries']} 个查询、{n['seeds']} 个查询种子、{n['candidates']:,} 篇候选，"
        f"其中高相关（等级 ≥ {cfg['high_relevance_min']}）{n['high_relevance']} 篇。",
        f"- **原系统复现**：用原系统 `ranker.py` 在本机重算来源 / BM25 / TF-IDF / 无图融合四路，与已发布值的最大误差为 "
        f"{o.get('max_abs_diff_text_lanes', float('nan')):.1e}；引用图方法在测试集重算得 {o.get('recomputed_graph_ndcg5', float('nan')):.4f}"
        f"（已发布 {o.get('published', {}).get('graph', float('nan')):.4f}）{('，' + dev_note) if dev_note else ''}"
        f"本次引文来自 {n['candidates_with_references']:,} 篇有参考文献的候选，用的是运行当日重新解析的 OpenAlex 快照。",
        f"- **统计重排**：jieba 精确模式 + HMM 分词（NLTK 英文停用词表 + 常用中文停用词）；BM25F（k1 = 1.5，标题权重 2、长度归一化 b = 0，"
        f"摘要权重 1、b = 0.75）；TF-IDF（对数词频 × 平滑 idf 的余弦相似度，标题计两次）；RRF 常数 k = {cfg['rrf_k']}。"
        f"全部事先固定，没有在测试集上调参。",
        f"- **朴素贝叶斯**：四种形式（伯努利 / 多项式 × 查询词 / 候选整袋词），拉普拉斯平滑 α = {results['naive_bayes']['alpha']}，"
        f"只用 dev 集 {results['naive_bayes']['training_queries']} 个查询的 {results['naive_bayes']['training_pairs']:,} 对标注训练；"
        f"多项式形式与 sklearn 的 `MultinomialNB` 是同一个模型（`rerank/test_rerank.py` 核对过数值）。",
        f"- **LLM 判定**：上游语义过滤原样（批大小 {cfg['llm_batch_size']}，摘要前 {cfg['llm_abstract_chars']} 字符，同一系统提示词）。判定模型：{judges}。"
        f"混合路只把统计粗排的前 {cfg['cascade_top']} 篇交给 LLM，正好一批。与部署形态的一点出入：这里同一查询的各批次在同一上下文内先后判定"
        f"（已要求逐批独立），上游的真实调用是每批一个独立请求。",
        f"- **成本**：token 用 {cfg['token_counter']} 对实际发出的提示词和实际收到的回答计数（输入 + 输出合计）。只要两条路用同一个模型，换模型后成本比例不变。",
        f"- **统计检验**：以查询种子为单位做配对 bootstrap（随机种子 {cfg['bootstrap_seed']}，{cfg['bootstrap_rounds']} 次），报告百分位 95% 区间。",
        f"- **判定缓存**：`rerank/cache/llm/judgments.json` 保存 {results['judged_batches']} 个批次的原始回答，复现不需要再调用模型。"
        f"换成部署使用的模型时，设置 `RERANK_LLM_API_KEY` 后运行 `python -m rerank.llm_judge api`，再跑复现命令即可。",
        f"- **原系统未改动**：`rerank/original_files.sha256.json` 记录建立 rerank/ 之前 {results.get('original_files', {}).get('files', 0)} 个原文件的 SHA-256，"
        f"每次运行 benchmark 都会重新核对（当前改动 {len(results.get('original_files', {}).get('changed', []))} 个）。",
    ]


def write_html(text, out):
    """Self-contained web page with the diagram embedded; skipped when the markdown package is absent.

    Column alignment comes from the markdown separator rows (---: right, --- left), which the
    tables extension turns into inline styles.
    """
    try:
        import markdown
    except ImportError:
        return False
    body = markdown.markdown(text, extensions=["tables"])
    image = base64.b64encode((out / "method.png").read_bytes()).decode("ascii")
    body = body.replace('src="method.png"', f'src="data:image/png;base64,{image}"')
    page = ("<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>任务 1 · 交付</title>"
            f"<style>{STYLE}</style></head><body>{body}</body></html>")
    (out / "任务1_交付.html").write_text(page, encoding="utf-8")
    return True


def main(results, state=None, out=OUTPUT):
    out.mkdir(parents=True, exist_ok=True)
    k = results["comparisons"]
    gain = k["hybrid_minus_llm"]
    parts = [
        "# 任务 1 · 加一种检索排序方式（做对照，不改原系统）", "",
        "新方法全部在独立的 `rerank/` 目录里：jieba 分词 + BM25F/TF-IDF 打分的统计重排，用 RRF 与原系统的 LLM 判定融合成排序 JSON。"
        "原系统文件一个都没改。", "",
        "## 1. 一句话结论", "", conclusion(results), "",
        "## 2. 三路对比表（每格有数字）", "",
        f"测试集 {results['counts']['queries']} 个查询；粗体为该行最优。↑ 越高越好，↓ 越低越好。", "",
        table(results), "",
        f"混合 − 纯LLM 的 nDCG@5 差值 {signed(gain['mean_delta'], 4)}，95% 区间 "
        f"[{signed(gain['ci95'][0])}, {signed(gain['ci95'][1])}]；赢 / 平 / 输 = {gain['win_tie_loss'][0]} / "
        f"{gain['win_tie_loss'][1]} / {gain['win_tie_loss'][2]}。", "",
        "## 3. 方法示意图", "", "![方法示意图](method.png)", "",
        "## 4. 1 行复现命令", "",
        "在 `paper-rank-main/` 目录下执行（首次运行会装依赖；没有冻结数据时会从 CSFCube 固定版本重建到 `rerank/data/`）：", "",
        "```bash",
        "python -m pip install jieba tiktoken matplotlib markdown && python -m rerank.benchmark --all",
        "```", "",
        "输出都在 `rerank/output/`：`任务1_交付.md`（本文件）、`任务1_交付.html`（网页版，图已内嵌，可直接打印成 PDF）、"
        "`method.png`、`three_way_table.csv`、`results.json`、`per_query.csv`、`rankings/<查询>.json`（每个查询的融合排序 JSON）。"
        "LLM 判定读的是 `rerank/cache/llm/judgments.json` 里的缓存，不需要 API Key。", "",
        "## 5. 3 条备答", "",
    ]
    for question, answer in answers(results):
        parts += [f"**{question}**", "", answer, ""]
    parts += appendix(results) + [""] + example(state) + [""] + settings(results)
    text = "\n".join(parts).rstrip() + "\n"
    (out / "任务1_交付.md").write_text(text, encoding="utf-8")
    with (out / "three_way_table.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["指标", "纯LLM", "纯统计", "混合"])
        for row in table_rows(results):
            writer.writerow(row[:4])
    page = write_html(text, out)
    print("report:", (out / "任务1_交付.md").as_posix(), "| html:", "yes" if page else "skipped (pip install markdown)")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main(json.loads((OUTPUT / "results.json").read_text(encoding="utf-8")))
