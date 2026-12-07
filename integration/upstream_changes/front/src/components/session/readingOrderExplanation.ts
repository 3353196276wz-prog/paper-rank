import type { WalkData, WalkEdge, WalkPaper } from "./citationWalkModel";

type PaperExplanation = {
  ranking: string;
  evidence: string;
  otherEvidence?: string;
  source: WalkPaper | null;
  flow: number;
};

/** Compare the actual reading list with the first K papers in the original retrieval order. */
export function readingOrderSummary(data: WalkData) {
  const limit = data.selected_count;
  const selected = data.status === "ready" && Array.isArray(data.nodes) && Number.isInteger(limit) && limit > 0
    ? data.nodes.filter((paper) => paper.final_rank <= limit).sort((a, b) => a.final_rank - b.final_rank)
    : [];
  const additions = selected.filter((paper) => paper.source_rank > limit);
  // When the reading list changes, the example must be an actual addition.
  // Prefer one that entered at the citation stage, then the highest-ranked other addition.
  const example = additions.find((paper) => paper.fusion_rank > limit)
    ?? additions[0]
    ?? selected.find((paper) => paper.fusion_rank > limit)
    ?? selected.find((paper) => paper.fusion_rank !== paper.final_rank)
    ?? selected.find((paper) => paper.source_rank !== paper.final_rank)
    ?? selected[0];
  return { selected, newCount: additions.length, example };
}

function cutoffExplanation(paper: WalkPaper, limit: number): string {
  if (limit === 0) return "本次设置为先读 0 篇。";
  if (paper.final_rank > limit) {
    if (paper.fusion_rank <= limit) return `结合主题匹配时它在前 ${limit} 篇内，计入引文关系后排到了清单之外。`;
    if (paper.source_rank <= limit) return `它原在前 ${limit} 篇内，结合主题匹配后排到清单外，最终也在清单外。`;
    return `本次先读前 ${limit} 篇，这篇排在清单之后。`;
  }
  if (paper.fusion_rank > limit) {
    if (paper.source_rank > limit) return `按原检索顺序，这篇排在前 ${limit} 篇之外。结合主题匹配后仍在清单外，计入引文关系后才进入清单。`;
    return `按原顺序它在前 ${limit} 篇内。结合主题匹配后一度排到清单外，计入引文关系后又回到清单。`;
  }
  if (paper.source_rank > limit) return `按原顺序它排在前 ${limit} 篇之外。结合主题匹配时它已进入先读清单，最终仍在其中。`;
  if (paper.source_rank === paper.fusion_rank && paper.fusion_rank === paper.final_rank) {
    return `三种排法都把它排在第 ${paper.final_rank} 名，它原本就在先读范围内。`;
  }
  if (paper.source_rank === paper.final_rank) {
    return `结合主题匹配时它的名次有变化，最终回到了原检索的第 ${paper.final_rank} 名。`;
  }
  return `它在三个阶段都属于先读的 ${limit} 篇，变化的是阅读次序。`;
}

function describeConnection(source: WalkPaper, edge: WalkEdge): string {
  if (edge.direct && edge.shared >= 2) {
    return `《${source.title}》直接引用了这篇论文，两篇还引用了 ${edge.shared} 篇相同的文献。`;
  }
  if (edge.direct) return `《${source.title}》直接引用了这篇论文。`;
  return `《${source.title}》和这篇论文引用了 ${edge.shared} 篇相同的文献。`;
}

/** One incoming path at steady state, using the same probability mass as ranker.walk. */
export function explainPaper(data: WalkData, paper: WalkPaper): PaperExplanation {
  const index = data.status === "ready" && Array.isArray(data.nodes)
    ? data.nodes.findIndex((item) => item.id === paper.id)
    : -1;
  const noSource = { source: null, flow: 0 };
  if (index < 0) {
    return { ranking: "本回合缺少这篇论文的排序记录。", evidence: "", ...noSource };
  }
  const rankedPaper = data.nodes[index];
  const ranking = cutoffExplanation(rankedPaper, data.selected_count);
  if (!Array.isArray(data.edges)) {
    return { ranking, evidence: "本回合的引文连接记录暂不可用。", ...noSource };
  }
  if (data.graph_share === 0 || data.walk_probability === 0) {
    return { ranking, evidence: "本回合按原检索顺序和主题匹配分数排序。", ...noSource };
  }
  if (!data.edges.length) {
    return { ranking, evidence: "本批候选之间没有记录到可用的引文连接，因此沿用结合主题匹配后的名次。", ...noSource };
  }
  let strongest: WalkEdge | undefined;
  let flow = 0;
  let strongestDirect: WalkEdge | undefined;
  let directFlow = 0;
  let connected = false;
  for (const edge of data.edges) {
    if (edge.i === index || edge.j === index) connected = true;
    if (edge.j !== index || (!edge.direct && edge.shared < 2)) continue;
    const upstream = data.nodes[edge.i];
    if (!upstream) continue;
    const incoming = data.walk_probability * upstream.stationary * edge.probability;
    if (edge.direct && incoming > directFlow) {
      strongestDirect = edge;
      directFlow = incoming;
    }
    if (incoming > flow) {
      strongest = edge;
      flow = incoming;
    }
  }
  if (strongest) {
    const source = data.nodes[strongest.i];
    return {
      ranking,
      evidence: describeConnection(source, strongest) + "在模拟读者沿论文关系到达这里的路径中，这条路径的访问概率最高。",
      otherEvidence: !strongest.direct && strongestDirect
        ? describeConnection(data.nodes[strongestDirect.i], strongestDirect)
        : undefined,
      source,
      flow,
    };
  }
  const evidence = connected
    ? "在这批候选中，没有沿已记录的引文连接传入这篇论文的访问概率。模拟读者可以按主题重新选到它。"
    : `在已收集的引文里，这篇论文和其他候选之间没有连接，保留了结合主题匹配后的第 ${rankedPaper.fusion_rank} 名。`;
  return { ranking, evidence, ...noSource };
}
