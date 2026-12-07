export type WalkPaper = {
  id: string;
  title: string;
  prior: number;
  stationary: number;
  source_rank: number;
  text_rank: number;
  fusion_rank: number;
  final_rank: number;
};
export type WalkEdge = {
  i: number;
  j: number;
  probability: number;
  weight: number;
  direct: boolean;
  shared: number;
};
export type EdgePair = { a: number; b: number; shared: number; forward: boolean; backward: boolean };
export type WalkData = {
  status: string;
  label?: string;
  topic?: string;
  reason?: string;
  selected_count: number;
  walk_probability: number;
  restart_probability: number;
  graph_share: number;
  nodes: WalkPaper[];
  edges: WalkEdge[];
};
export type WalkModel = {
  data: WalkData;
  nodes: WalkPaper[];
  prior: number[];
  incoming: WalkEdge[][];
  outgoing: WalkEdge[][];
  pairs: EdgePair[];
  order: number[];
  base: number[];
};
export type ReaderMove = { from: number; to: number; kind: "edge" | "restart" | "dangling"; edge?: WalkEdge };
export const TOLERANCE = 1e-10;
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);

function isDistribution(values: number[]) {
  return values.every((x) => Number.isFinite(x) && x >= 0) && Math.abs(sum(values) - 1) < 1e-6;
}
export function prepareModel(input: unknown): WalkModel {
  const data = input as WalkData;
  if (!data || data.status !== "ready" || !Array.isArray(data.nodes) || !data.nodes.length)
    throw new Error(
      data?.status === "empty" ? "本回合保留 0 篇候选。" : data?.reason || "暂无完整的引文排序数据。",
    );
  const nodes = data.nodes,
    n = nodes.length;
  if (
    !Number.isInteger(data.selected_count) ||
    data.selected_count < 0 ||
    data.selected_count > n ||
    nodes.some((p) => !p || typeof p.title !== "string" || typeof p.id !== "string") ||
    new Set(nodes.map((p) => p.id)).size !== n
  )
    throw new Error("候选论文的标识或篇数无效。");
  for (const key of ["source_rank", "text_rank", "fusion_rank", "final_rank"] as const) {
    const ranks = nodes.map((p) => p[key]);
    if (ranks.some((r) => !Number.isInteger(r) || r < 1 || r > n) || new Set(ranks).size !== n)
      throw new Error("候选论文的名次无效。");
  }
  const prior = nodes.map((p) => p.prior);
  if (
    !isDistribution(prior) ||
    !isDistribution(nodes.map((p) => p.stationary)) ||
    ![data.walk_probability, data.restart_probability, data.graph_share].every(
      (v) => Number.isFinite(v) && v >= 0 && v <= 1,
    ) ||
    Math.abs(data.walk_probability + data.restart_probability - 1) > 1e-8 ||
    !Array.isArray(data.edges)
  )
    throw new Error("候选概率或算法参数无效。");
  const incoming: WalkEdge[][] = nodes.map(() => []),
    outgoing: WalkEdge[][] = nodes.map(() => []);
  const connections = new Map<string, EdgePair>();
  for (const e of data.edges) {
    if (
      ![e.i, e.j].every((i) => Number.isInteger(i) && i >= 0 && i < n) ||
      e.i === e.j ||
      !Number.isFinite(e.probability) ||
      e.probability <= 0 ||
      e.probability > 1 + 1e-8
    )
      throw new Error("引文图包含无效转移。");
    incoming[e.j].push(e);
    outgoing[e.i].push(e);
    const a = Math.min(e.i, e.j),
      b = Math.max(e.i, e.j),
      key = a + "-" + b;
    const pair = connections.get(key) ?? { a, b, shared: 0, forward: false, backward: false };
    pair.shared = Math.max(pair.shared, e.shared || 0);
    if (e.direct) pair[e.i === a ? "forward" : "backward"] = true;
    connections.set(key, pair);
  }
  if (outgoing.some((row) => row.length && !isDistribution(row.map((e) => e.probability))))
    throw new Error("出边概率无效。");
  const indices = nodes.map((_, i) => i);
  return {
    data,
    nodes,
    prior,
    incoming,
    outgoing,
    pairs: [...connections.values()],
    order: [...indices].sort((a, b) => nodes[a].final_rank - nodes[b].final_rank),
    base: [...indices].sort((a, b) => nodes[a].fusion_rank - nodes[b].fusion_rank),
  };
}
export function propagate(m: WalkModel, vector: number[]) {
  let dangling = 0;
  m.outgoing.forEach((row, i) => {
    if (!row.length) dangling += vector[i];
  });
  const follow = m.data.walk_probability;
  const next = m.prior.map((p) => (1 - follow + follow * dangling) * p);
  m.outgoing.forEach((row, i) =>
    row.forEach((e) => {
      next[e.j] += follow * vector[i] * e.probability;
    }),
  );
  return { next, delta: sum(next.map((x, i) => Math.abs(x - vector[i]))) };
}
export function blendedOrder(m: WalkModel, vector: number[]) {
  const fraction = m.data.graph_share,
    scores = vector.map((p, i) => (1 - fraction) * m.prior[i] + fraction * p);
  const linked = (i: number) => Boolean(m.incoming[i].length || m.outgoing[i].length);
  const connected = m.base
    .filter(linked)
    .sort((a, b) => scores[b] - scores[a] || m.nodes[a].fusion_rank - m.nodes[b].fusion_rank);
  let k = 0;
  return m.base.map((i) => (linked(i) ? connected[k++] : i));
}
export function sample(weights: number[], random = Math.random): number {
  let draw = random() * sum(weights);
  for (let i = 0; i < weights.length; i++) {
    draw -= weights[i];
    if (draw < 0) return i;
  }
  return weights.length - 1;
}
export function moveReader(m: WalkModel, from: number, random = Math.random): ReaderMove {
  const outgoing = m.outgoing[from];
  if (!outgoing.length) return { from, to: sample(m.prior, random), kind: "dangling" };
  if (random() >= m.data.walk_probability) return { from, to: sample(m.prior, random), kind: "restart" };
  const edge =
    outgoing[
      sample(
        outgoing.map((e) => e.probability),
        random,
      )
    ];
  return { from, to: edge.j, edge, kind: "edge" };
}
export function edgeEvidence(e: WalkEdge): string {
  return [e.direct ? "直接引用" : "", e.shared >= 2 ? "共享 " + e.shared + " 条参考文献" : ""]
    .filter(Boolean)
    .join("，");
}
export const percent = (x: number) => (x * 100).toFixed(2) + "%";
