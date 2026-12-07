"""Method diagram for task 1, drawn from results.json so every number matches the comparison table."""
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "rerank" / "output"
CJK = ("Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Source Han Sans SC", "Arial Unicode MS")
INK = "#1f2328"
GREY = ("#f1f2f4", "#6b7280")
ORANGE, BLUE, GREEN = "#c2571a", "#2458b3", "#1f7a46"
LIGHT = {"llm": ("#fdebe0", ORANGE), "stat": ("#dfe9fb", BLUE), "hybrid": ("#dcf2e5", GREEN)}
LABEL = {"llm": "① 纯LLM", "stat": "② 纯统计", "hybrid": "③ 混合"}
DARK = {"llm": ORANGE, "stat": BLUE, "hybrid": GREEN}


def cjk_font():
    names = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in CJK if name in names), "DejaVu Sans")


def box(ax, x0, y0, x1, y1, text, fill, edge, size=11, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.14",
                                fc=fill, ec=edge, lw=1.5))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=size, weight=weight,
            color=color, linespacing=1.4)


def arrow(ax, points, color, lw=1.7):
    """Polyline through `points` with a single head on the last segment."""
    if len(points) > 2:
        ax.plot([p[0] for p in points[:-1]], [p[1] for p in points[:-1]], color=color, lw=lw,
                solid_capstyle="round", solid_joinstyle="round")
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0))


def main(results, out=OUTPUT):
    plt.rcParams["font.family"] = cjk_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(16, 9), dpi=170)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    scores, cost, counts = results["scores"], results["cost"], results["counts"]
    nd = {lane: scores[lane]["ndcg5"] for lane in LIGHT}

    def tokens(lane):
        return f"{cost[lane]['tokens']:,.0f}"

    ax.text(0.4, 8.62, "任务 1 · 三路检索排序对比：jieba + BM25/TF-IDF 统计重排 ⊕ LLM 判定，用 RRF 融合",
            fontsize=17, weight="bold", color=INK, va="center")
    ax.text(0.4, 8.12, f"候选池：CSFCube 测试集 {counts['queries']} 个查询、{counts['candidates']:,} 篇候选，"
                       f"平均 {cost['candidates_per_query']:.0f} 篇/查询；三路使用同一候选池和同一人工标注",
            fontsize=11, color="#4b5563", va="center")

    box(ax, 0.4, 3.5, 2.5, 5.5, f"候选池\nN 篇论文\n标题 + 摘要\n（平均 {cost['candidates_per_query']:.0f} 篇/查询）", *GREY, size=11, weight="bold")

    # Lane 1: pure LLM, the upstream semantic filter verbatim.
    fill, edge = LIGHT["llm"]
    box(ax, 4.2, 6.3, 7.3, 7.5, "LLM 语义过滤（上游原样）\n20 篇一批 · 判完全部 N 篇", fill, edge, size=11.5, weight="bold")
    box(ax, 8.3, 6.3, 11.5, 7.5, "保留的论文维持来源顺序\n（只过滤，不重排）", fill, edge, size=11)
    box(ax, 12.4, 6.15, 15.7, 7.65,
        f"{LABEL['llm']}\nnDCG@5 = {nd['llm']:.4f}\n{cost['llm']['calls']:.2f} 次调用/查询\n{tokens('llm')} token/查询",
        fill, edge, size=11.5, weight="bold")
    arrow(ax, [(1.45, 5.5), (1.45, 6.9), (4.2, 6.9)], ORANGE)
    arrow(ax, [(7.3, 6.9), (8.3, 6.9)], ORANGE)
    arrow(ax, [(11.5, 6.9), (12.4, 6.9)], ORANGE)
    ax.text(4.2, 7.72, LABEL["llm"], fontsize=12.5, weight="bold", color=ORANGE)

    # Lane 2: pure statistics.
    fill, edge = LIGHT["stat"]
    box(ax, 3.3, 3.9, 5.0, 5.1, "jieba 分词\n（中英文同一套）", fill, edge, size=11, weight="bold")
    box(ax, 5.9, 4.95, 7.7, 5.75, "BM25F 打分", fill, edge, size=11.5, weight="bold")
    box(ax, 5.9, 3.25, 7.7, 4.05, "TF-IDF 打分", fill, edge, size=11.5, weight="bold")
    box(ax, 8.6, 3.95, 10.8, 5.05, "RRF 融合\nk = 60", fill, edge, size=11.5, weight="bold")
    box(ax, 12.4, 3.95, 15.7, 5.05,
        f"{LABEL['stat']}\nnDCG@5 = {nd['stat']:.4f}\n0 次调用 · 0 token", fill, edge, size=11.5, weight="bold")
    arrow(ax, [(2.5, 4.5), (3.3, 4.5)], BLUE)
    arrow(ax, [(5.0, 4.8), (5.9, 5.35)], BLUE)
    arrow(ax, [(5.0, 4.2), (5.9, 3.65)], BLUE)
    arrow(ax, [(7.7, 5.35), (8.6, 4.8)], BLUE)
    arrow(ax, [(7.7, 3.65), (8.6, 4.2)], BLUE)
    arrow(ax, [(10.8, 4.5), (12.4, 4.5)], BLUE)
    ax.text(3.3, 5.32, LABEL["stat"], fontsize=12.5, weight="bold", color=BLUE)

    # Lane 3: hybrid cascade. The statistical order feeds both the top-K cut and the final fusion.
    fill, edge = LIGHT["hybrid"]
    top = results["config"]["cascade_top"]
    box(ax, 8.6, 1.4, 10.8, 2.6, f"只取统计粗排前 {top} 篇\nLLM 精判（1 批）", fill, edge, size=11.5, weight="bold")
    box(ax, 11.2, 1.4, 13.25, 2.6, "RRF 融合\n统计名次 ⊕ LLM 名次\n→ 融合排序 JSON", fill, edge, size=10, weight="bold")
    box(ax, 13.65, 1.15, 15.7, 2.85,
        f"{LABEL['hybrid']}\nnDCG@5 = {nd['hybrid']:.4f}\n{cost['hybrid']['calls']:.2f} 次调用/查询\n{tokens('hybrid')} token/查询\n"
        f"成本 −{cost['saved_pct']:.1f}%", fill, edge, size=10.5, weight="bold")
    arrow(ax, [(9.7, 3.95), (9.7, 2.6)], GREEN)
    arrow(ax, [(10.8, 2.0), (11.2, 2.0)], GREEN)
    arrow(ax, [(10.8, 4.15), (12.225, 4.15), (12.225, 2.6)], GREEN)
    arrow(ax, [(13.25, 2.0), (13.65, 2.0)], GREEN)
    ax.text(8.6, 2.82, LABEL["hybrid"], fontsize=12.5, weight="bold", color=GREEN)
    ax.text(9.82, 3.28, f"取前 {top} 篇", fontsize=9.5, color=GREEN, va="center")
    ax.text(12.35, 3.28, "全部 N 篇的统计名次", fontsize=9.5, color=GREEN, va="center")

    ax.add_patch(FancyBboxPatch((0.4, 0.35), 15.3, 0.55, boxstyle="round,pad=0,rounding_size=0.1",
                                fc="#f6f7f9", ec="#d5d9df", lw=1))
    judge = json.loads(results["judges"][0])["model"] if results.get("judges") else "LLM"
    ax.text(0.65, 0.625,
            f"LLM 判定 = 上游 Paper-Agent 语义过滤（判定模型 {judge}，提示词、批大小 20、摘要前 1000 字符与上游一致）；"
            "token 按 tiktoken cl100k_base 对实际提示词计数；原系统未修改（44 个文件 SHA-256 一致）",
            fontsize=9.5, color="#4b5563", va="center")
    fig.savefig(out / "method.png", facecolor="white", bbox_inches="tight", pad_inches=0.2)
    fig.savefig(out / "method.svg", facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print("figure:", (out / "method.png").as_posix())


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main(json.loads((OUTPUT / "results.json").read_text(encoding="utf-8")))
