<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, useId, watch } from "vue";
import { percent, type ReaderMove, type WalkModel } from "./citationWalkModel";

const props = defineProps<{
  model: WalkModel;
  active: number;
  full: boolean;
  readerMode: boolean;
  vector: number[];
  reader: number;
  move: ReaderMove | null;
  step: number;
}>();
const emit = defineEmits<{ select: [index: number] }>();
type Point = { x: number; y: number };
type Connection = { from: number; to: number; curve: number; kind: "cite" | "shared"; shared: number };

const host = ref<HTMLElement | null>(null);
const width = ref(640);
const narrow = computed(() => width.value < 500);
const reduced = ref(false);
const markerId = "citation-walk-" + useId();
const travel = ref<SVGAnimationElement | null>(null);
const pulse = ref<SVGAnimationElement | null>(null);
const fade = ref<SVGAnimationElement | null>(null);
let observer: ResizeObserver | undefined;
let preference: MediaQueryList | undefined;

function updateMotion() {
  reduced.value = preference?.matches ?? false;
}
onMounted(() => {
  preference = window.matchMedia("(prefers-reduced-motion: reduce)");
  updateMotion();
  preference.addEventListener("change", updateMotion);
  observer = new ResizeObserver(([entry]) => {
    if (entry.contentRect.width > 0) width.value = Math.round(entry.contentRect.width);
  });
  if (host.value) observer.observe(host.value);
});
onBeforeUnmount(() => {
  observer?.disconnect();
  preference?.removeEventListener("change", updateMotion);
});

const groups = computed(() => {
  const connected: number[] = [];
  const isolated: number[] = [];
  for (const i of props.model.order) {
    const group = props.model.incoming[i].length || props.model.outgoing[i].length ? connected : isolated;
    group.push(i);
  }
  return { connected, isolated };
});

const visible = computed(() => {
  if (props.full) return props.model.order;
  const { model, active } = props;
  const weights = new Map<number, number>();
  const limit = narrow.value ? 4 : 6;
  for (const e of model.incoming[active]) {
    weights.set(e.i, (weights.get(e.i) ?? 0) + model.nodes[e.i].stationary * e.probability);
  }
  for (const e of model.outgoing[active]) {
    weights.set(e.j, (weights.get(e.j) ?? 0) + model.nodes[active].stationary * e.probability);
  }
  const neighbors = [...weights]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, limit)
    .map(([i]) => i);
  const move = props.move;
  if (props.readerMode && move?.kind === "edge" && move.to === active && !neighbors.includes(move.from)) {
    if (neighbors.length === limit) neighbors.pop();
    neighbors.push(move.from);
  }
  return [active, ...neighbors];
});
const neighborCount = computed(
  () =>
    new Set([
      ...props.model.incoming[props.active].map((edge) => edge.i),
      ...props.model.outgoing[props.active].map((edge) => edge.j),
    ]).size,
);

const localHeight = computed(() => {
  if (visible.value.length === 1) return 122;
  if (visible.value.length <= 3) return narrow.value ? 208 : 192;
  return narrow.value ? 302 : 272;
});
const networkHeight = computed(() => {
  const n = groups.value.connected.length;
  if (!n) return 0;
  if (n <= 7) return narrow.value ? 206 : 178;
  if (n > 35) return narrow.value ? 272 : 244;
  return 218;
});
const columns = computed(() => Math.max(1, Math.floor((width.value - 26) / 32)));
const height = computed(() => {
  if (!props.full) return localHeight.value;
  const count = groups.value.isolated.length;
  return networkHeight.value + (count ? 33 + 28 * Math.ceil(count / columns.value) : 0);
});

// Compute the topology once per candidate graph. Responsive scaling does not change the
// positions of disconnected components relative to each other when a reader takes a step.
const topology = computed(() => {
  const ids = groups.value.connected;
  const count = ids.length;
  const indices = new Map(ids.map((id, i) => [id, i]));
  const springs = props.model.pairs.map(({ a, b }) => [indices.get(a)!, indices.get(b)!]);
  const points = ids.map((_, i) => {
    const angle = (i + 0.5) * 2.39996323;
    const radius = Math.sqrt((i + 0.8) / count);
    return { x: radius * Math.cos(angle) * 220, y: radius * Math.sin(angle) * 150 };
  });
  if (count > 190) return points;
  const span = Math.max(27, 120 / Math.sqrt(Math.max(1, count / 5)));
  for (let round = 0; round < 64; round++) {
    const force = points.map(({ x, y }) => ({ x: -x * 0.003, y: -y * 0.006 }));
    for (let i = 0; i < count; i++) {
      for (let j = i + 1; j < count; j++) {
        const dx = points[j].x - points[i].x;
        const dy = points[j].y - points[i].y;
        const squared = Math.max(10, dx * dx + dy * dy);
        const repulsion = 2900 / (squared * Math.sqrt(squared));
        force[i].x -= dx * repulsion;
        force[i].y -= dy * repulsion;
        force[j].x += dx * repulsion;
        force[j].y += dy * repulsion;
      }
    }
    for (const [a, b] of springs) {
      const dx = points[b].x - points[a].x;
      const dy = points[b].y - points[a].y;
      const length = Math.max(1, Math.hypot(dx, dy));
      const attraction = (0.022 * (length - span)) / length;
      force[a].x += dx * attraction;
      force[a].y += dy * attraction;
      force[b].x -= dx * attraction;
      force[b].y -= dy * attraction;
    }
    points.forEach((p, i) => {
      p.x += Math.max(-6, Math.min(6, force[i].x));
      p.y += Math.max(-6, Math.min(6, force[i].y));
    });
  }
  return points;
});

const positions = computed(() => {
  const result = new Map<number, Point>();
  const w = width.value;
  if (props.full) {
    const points = topology.value;
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);
    const left = Math.min(...xs),
      right = Math.max(...xs);
    const top = Math.min(...ys),
      bottom = Math.max(...ys);
    const xInset = Math.min(54, 0.12 * w);
    const yInset = 25;
    const scale = (v: number, min: number, max: number) => (max === min ? 0.5 : (v - min) / (max - min));
    groups.value.connected.forEach((id, i) => {
      const p = points[i];
      result.set(id, {
        x: xInset + scale(p.x, left, right) * (w - 2 * xInset),
        y: yInset + scale(p.y, top, bottom) * (networkHeight.value - 2 * yInset),
      });
    });
    // The same network may occupy 320 or 900 screen pixels. Separate overlapping
    // circles in screen space after projecting the topology into this viewport.
    const placed = [...result.values()];
    if (placed.length <= 190) {
      const clearance = placed.length > 35 ? 17 : 31;
      for (let pass = 0; pass < 18; pass++) {
        for (let i = 0; i < placed.length; i++) {
          for (let j = i + 1; j < placed.length; j++) {
            const a = placed[i],
              b = placed[j];
            const dx = b.x - a.x || 0.01,
              dy = b.y - a.y;
            const distance = Math.hypot(dx, dy);
            if (distance >= clearance) continue;
            const shift = (clearance - distance) / (2 * distance);
            a.x -= dx * shift;
            a.y -= dy * shift;
            b.x += dx * shift;
            b.y += dy * shift;
          }
        }
        for (const p of placed) {
          p.x = Math.min(w - 15, Math.max(15, p.x));
          p.y = Math.min(networkHeight.value - 15, Math.max(15, p.y));
        }
      }
    }
    groups.value.isolated.forEach((id, i) => {
      result.set(id, {
        x: 24 + 32 * (i % columns.value),
        y: networkHeight.value + 39 + 28 * Math.floor(i / columns.value),
      });
    });
    return result;
  }
  const [focus, ...neighbors] = visible.value;
  const n = neighbors.length;
  const h = localHeight.value;
  if (n <= 2) {
    if (n === 0) {
      result.set(focus, { x: w / 2, y: 51 });
    } else if (n === 1) {
      result.set(focus, { x: w * 0.26, y: h * 0.32 });
      result.set(neighbors[0], { x: w * 0.74, y: h * 0.63 });
    } else {
      result.set(focus, { x: w / 2, y: 62 });
      neighbors.forEach((id, k) => result.set(id, { x: w * (k ? 0.76 : 0.24), y: h - 55 }));
    }
    return result;
  }
  const center = { x: w / 2, y: h / 2 };
  result.set(focus, center);
  // Use the left/right flanks first; on compact screens this keeps titles out of the central column.
  neighbors.forEach((id, k) => {
    const angle = ((k + 0.5) * 2 * Math.PI) / n - Math.PI / 2;
    result.set(id, {
      x: center.x + Math.cos(angle) * (w / 2 - (narrow.value ? 43 : 65)),
      y: center.y + Math.sin(angle) * (h / 2 - 54),
    });
  });
  return result;
});

const maxProbability = computed(() => Math.max(...props.vector, Number.EPSILON));
function isIsolated(i: number) {
  return !props.model.incoming[i].length && !props.model.outgoing[i].length;
}
function radius(i: number) {
  const strength = props.readerMode ? 0.6 : Math.sqrt(props.vector[i] / maxProbability.value);
  if (!props.full) return 11 + 5 * strength + (i === props.active ? 3 : 0);
  if (isIsolated(i)) return 9 + 2 * strength;
  if (groups.value.connected.length > 35) return 3.8 + 4.4 * strength + (i === props.active ? 3 : 0);
  return 9 + 4 * strength + (i === props.active ? 2 : 0);
}
function segment(from: number, to: number, curve: number) {
  const p = positions.value.get(from),
    q = positions.value.get(to);
  if (!p || !q) return "";
  const dx = q.x - p.x,
    dy = q.y - p.y;
  const length = Math.max(1, Math.hypot(dx, dy));
  const bend = {
    x: (p.x + q.x) / 2 - (dy / length) * curve,
    y: (p.y + q.y) / 2 + (dx / length) * curve,
  };
  const clipped = (start: Point, distance: number) => {
    const len = Math.max(1, Math.hypot(bend.x - start.x, bend.y - start.y));
    return {
      x: start.x + (distance * (bend.x - start.x)) / len,
      y: start.y + (distance * (bend.y - start.y)) / len,
    };
  };
  const a = clipped(p, radius(from) + 3.5),
    b = clipped(q, radius(to) + 4);
  return "M" + a.x + "," + a.y + " Q" + bend.x + "," + bend.y + " " + b.x + "," + b.y;
}
const lines = computed(() => {
  const connections: Connection[] = [];
  for (const { a, b, forward, backward, shared } of props.model.pairs) {
    if (!positions.value.has(a) || !positions.value.has(b)) continue;
    if (shared >= 2)
      connections.push({ from: a, to: b, curve: forward || backward ? 27 : 0, kind: "shared", shared });
    if (forward) connections.push({ from: a, to: b, curve: backward ? -15 : 0, kind: "cite", shared });
    if (backward) connections.push({ from: b, to: a, curve: forward ? -15 : 0, kind: "cite", shared });
  }
  return connections
    .map((c) => ({
      ...c,
      key: [c.from, c.to, c.kind].join("-"),
      path: segment(c.from, c.to, c.curve),
      incident: c.from === props.active || c.to === props.active,
    }))
    .sort((a, b) => Number(a.incident) - Number(b.incident));
});

function shortTitle(title: string) {
  const limit = narrow.value ? 14 : 20;
  const words = title.trim().split(/\s+/);
  const lines: string[] = [""];
  for (const word of words) {
    const i = lines.length - 1;
    const candidate = [lines[i], word].filter(Boolean).join(" ");
    if (candidate.length <= limit) {
      lines[i] = candidate;
    } else if (!lines[i] || lines.length === 2) {
      lines[i] =
        Array.from(candidate)
          .slice(0, limit - 1)
          .join("") + "…";
      break;
    } else {
      lines.push(word.length > limit ? word.slice(0, limit - 1) + "…" : word);
    }
  }
  return lines;
}
const dots = computed(() =>
  [...visible.value.filter((i) => i !== props.active), props.active].map((i) => {
    const point = positions.value.get(i)!;
    const label = shortTitle(props.model.nodes[i].title);
    const above = visible.value.length > 1 && point.y < localHeight.value * 0.43;
    const r = radius(i);
    return {
      i,
      point,
      r,
      label,
      paper: props.model.nodes[i],
      isolated: isIsolated(i),
      reader: props.readerMode && props.reader === i,
      labelY: above ? -r - 10 - 13 * (label.length - 1) : r + 15,
      probabilityY: above ? r + 15 : -r - 8,
    };
  }),
);
const movingPath = computed(() => {
  const move = props.move;
  if (!props.readerMode || move?.kind !== "edge") return "";
  const direct = lines.value.find((c) => c.from === move.from && c.to === move.to && c.kind === "cite");
  if (direct) return direct.path;
  const common = lines.value.find(
    (c) =>
      c.kind === "shared" &&
      ((c.from === move.from && c.to === move.to) || (c.to === move.from && c.from === move.to)),
  );
  return common ? segment(move.from, move.to, common.from === move.from ? common.curve : -common.curve) : "";
});
const landing = computed(() =>
  props.readerMode && props.move && props.move.kind !== "edge"
    ? positions.value.get(props.move.to)
    : undefined,
);
watch(
  () => [props.step, props.move],
  async () => {
    await nextTick();
    if (!reduced.value) {
      travel.value?.beginElement();
      pulse.value?.beginElement();
      fade.value?.beginElement();
    }
  },
);

function navigate(event: KeyboardEvent, index: number) {
  const keys = ["ArrowRight", "ArrowDown", "ArrowLeft", "ArrowUp", "Home", "End"];
  if (!keys.includes(event.key)) return;
  event.preventDefault();
  const ids = visible.value;
  const pos = ids.indexOf(index);
  const delta = keys.indexOf(event.key) < 2 ? 1 : -1;
  let next = ids[(pos + delta + ids.length) % ids.length];
  if (event.key === "Home") next = ids[0];
  if (event.key === "End") next = ids[ids.length - 1];
  emit("select", next);
  nextTick(() => host.value?.querySelector<SVGElement>('[data-walk-node="' + next + '"]')?.focus());
}
const marker = (kind: string) => "url(#" + markerId + "-" + kind + ")";
</script>
<template>
  <figure ref="host" class="walk-diagram">
    <figcaption>
      <span v-if="full">全图 {{ model.nodes.length }} 篇 · {{ model.pairs.length }} 对有连接</span>
      <span v-else-if="!neighborCount">本篇与其他候选无连接</span>
      <span v-else>相邻论文 {{ visible.length - 1 }} / {{ neighborCount }} 篇</span>
      <span>节点编号为最终名次</span>
    </figcaption>
    <svg
      class="network"
      :class="{ overview: full, dense: full && groups.connected.length > 35 }"
      :viewBox="'0 0 ' + width + ' ' + height"
      :style="{ height: height + 'px' }"
      role="group"
      aria-label="可选择节点的候选论文引文图"
    >
      <defs>
        <marker
          v-for="kind in ['cite', 'shared', 'travel']"
          :key="kind"
          :id="markerId + '-' + kind"
          viewBox="0 0 8 8"
          refX="7.8"
          refY="4"
          :markerWidth="full && groups.connected.length > 35 ? 5.4 : 8"
          :markerHeight="full && groups.connected.length > 35 ? 5.4 : 8"
          orient="auto-start-reverse"
          markerUnits="userSpaceOnUse"
        >
          <path d="M0,0 L8,4 L0,8 L1.6,4 Z" :class="'arrow-' + kind" />
        </marker>
      </defs>
      <g v-if="full && groups.isolated.length" class="isolate-lane" aria-hidden="true">
        <line v-if="networkHeight" x1="10" :x2="width - 10" :y1="networkHeight" :y2="networkHeight" />
        <text x="14" :y="networkHeight + 18">与其他候选无连接 · {{ groups.isolated.length }} 篇</text>
      </g>
      <path
        v-for="e in lines"
        :key="e.key"
        :d="e.path"
        class="edge"
        :class="[e.kind, { incident: e.incident }]"
        :marker-end="marker(e.kind)"
        :marker-start="e.kind === 'shared' ? marker(e.kind) : undefined"
      >
        <title>{{ e.kind === "cite" ? "直接引用" : "共享 " + e.shared + " 条参考文献" }}</title>
      </path>
      <path v-if="movingPath" :d="movingPath" class="edge travelled" :marker-end="marker('travel')" />
      <g
        v-for="v in dots"
        :key="v.i"
        :transform="'translate(' + v.point.x + ',' + v.point.y + ')'"
        class="node"
        :class="{ selected: v.i === active, reader: v.reader, isolated: v.isolated }"
        :data-walk-node="v.i"
        role="button"
        :tabindex="!full || v.i === active ? 0 : -1"
        :aria-pressed="v.i === active"
        :aria-label="'最终第 ' + v.paper.final_rank + ' 名，' + v.paper.title"
        @click="emit('select', v.i)"
        @keydown="navigate($event, v.i)"
        @keydown.enter.prevent="emit('select', v.i)"
        @keydown.space.prevent="emit('select', v.i)"
      >
        <title>第 {{ v.paper.final_rank }} 名 · {{ v.paper.title }}</title>
        <circle
          class="hit"
          :r="Math.max(full && groups.connected.length > 35 && !v.isolated ? 7 : 13, v.r + 2)"
        />
        <circle v-if="v.i === active" class="selected-ring" :r="v.r + 3" />
        <circle v-if="v.reader" class="reader-ring" :r="v.r + (v.i === active ? 6 : 4)" />
        <circle class="disc" :r="v.r" />
        <text
          v-if="
            !full ||
            groups.connected.length <= 35 ||
            v.isolated ||
            v.i === active ||
            v.reader ||
            v.paper.final_rank <= 5
          "
          class="number"
          :class="{ small: full && (v.isolated || groups.connected.length > 35) }"
          dy=".34em"
          text-anchor="middle"
        >
          {{ v.paper.final_rank }}
        </text>
        <template v-if="!full">
          <text class="label" :y="v.labelY" text-anchor="middle">
            <tspan v-for="(line, k) in v.label" :key="k" x="0" :dy="k ? 13 : 0">{{ line }}</tspan>
          </text>
          <text v-if="!readerMode" class="prob" :y="v.probabilityY" text-anchor="middle">
            {{ percent(vector[v.i]) }}
          </text>
        </template>
      </g>
      <circle
        v-if="movingPath && !reduced"
        :key="'travel' + step"
        class="traveller"
        r="5"
        pointer-events="none"
      >
        <animateMotion ref="travel" :path="movingPath" dur=".55s" begin="indefinite" fill="freeze" />
      </circle>
      <circle
        v-if="landing && !reduced && move"
        :key="'restart' + step"
        class="pulse"
        :cx="landing.x"
        :cy="landing.y"
        :r="radius(move.to) + 5"
        pointer-events="none"
      >
        <animate
          ref="pulse"
          attributeName="r"
          :from="radius(move.to) + 5"
          :to="radius(move.to) + 24"
          dur=".6s"
          begin="indefinite"
          fill="freeze"
        />
        <animate
          ref="fade"
          attributeName="opacity"
          from="1"
          to="0"
          dur=".6s"
          begin="indefinite"
          fill="freeze"
        />
      </circle>
    </svg>
    <div class="key">
      <span><i class="direct" aria-hidden="true"></i>箭头指向被引论文</span>
      <span><i class="common" aria-hidden="true"></i>共享参考文献</span>
      <span v-if="readerMode"><i class="walker" aria-hidden="true"></i>读者当前位置</span>
    </div>
  </figure>
</template>
<style scoped>
.walk-diagram {
  margin: 0;
  min-width: 0;
}
figcaption,
.key {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 3px 14px;
  color: var(--text-soft);
  font-size: 0.76rem;
  line-height: 1.4;
}
figcaption {
  justify-content: space-between;
}
.network {
  display: block;
  width: 100%;
  margin: 6px 0;
  overflow: hidden;
  background: var(--surface-muted);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
}
.edge {
  fill: none;
  pointer-events: stroke;
  stroke-width: 1.45;
  opacity: 0.55;
}
.edge.incident {
  stroke-width: 1.9;
  opacity: 0.98;
}
.dense .edge {
  stroke-width: 0.85;
  opacity: 0.3;
}
.dense .edge.incident {
  stroke-width: 1.6;
  opacity: 0.92;
}
.cite {
  stroke: var(--accent);
}
.shared {
  stroke: var(--success);
  stroke-dasharray: 4 4;
}
.arrow-cite {
  fill: var(--accent);
}
.arrow-shared {
  fill: var(--success);
}
.edge.travelled,
.dense .edge.travelled {
  stroke: var(--warning);
  stroke-width: 3.2;
  opacity: 1;
}
.arrow-travel,
.traveller {
  fill: var(--warning);
}
.traveller {
  stroke: var(--surface-strong);
  stroke-width: 1.8;
}
.node {
  cursor: pointer;
}
.node:focus {
  outline: none;
}
.hit {
  fill: transparent;
}
.disc {
  fill: var(--surface-strong);
  stroke: var(--accent);
  stroke-width: 1.6;
}
.isolated .disc {
  stroke: var(--text-faint);
  stroke-width: 1;
}
.isolated .number {
  fill: var(--text-soft);
}
.selected .disc {
  fill: var(--accent);
  stroke: var(--accent);
}
.selected .number {
  fill: white;
}
.selected-ring,
.reader-ring,
.pulse {
  fill: none;
  pointer-events: none;
}
.selected-ring {
  stroke: var(--accent);
  stroke-width: 1.4;
}
.reader-ring,
.pulse {
  stroke: var(--warning);
  stroke-width: 2.4;
}
.pulse {
  stroke-dasharray: 3 3;
}
.node:focus-visible .disc,
.node:hover .disc {
  stroke: var(--text);
  stroke-width: 2.6;
}
.number {
  font: 700 12px var(--font-mono);
  fill: var(--text);
  user-select: none;
}
.number.small {
  font-size: 10px;
}
.label,
.prob {
  fill: var(--text);
  font: 600 12px var(--font-sans);
  paint-order: stroke;
  stroke: var(--surface-muted);
  stroke-width: 3.5px;
  stroke-linejoin: round;
  pointer-events: none;
}
.prob {
  fill: var(--text-soft);
  font: 600 10.5px var(--font-mono);
}
.selected .prob {
  fill: var(--accent);
}
.isolate-lane line {
  stroke: var(--border-strong);
}
.isolate-lane text {
  font: 500 11px var(--font-sans);
  fill: var(--text-soft);
}
.key span {
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.key i {
  flex: none;
  display: inline-block;
}
.direct,
.common {
  position: relative;
  width: 19px;
  border-top: 2px solid var(--accent);
}
.direct::after {
  content: "";
  position: absolute;
  top: -4px;
  right: -1px;
  border-left: 5px solid var(--accent);
  border-top: 3px solid transparent;
  border-bottom: 3px solid transparent;
}
.common {
  border-top: 2px dashed var(--success);
}
.walker {
  width: 10px;
  height: 10px;
  border: 2px solid var(--warning);
  border-radius: 50%;
}
</style>
