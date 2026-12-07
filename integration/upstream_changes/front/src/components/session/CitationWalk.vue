<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, useId, watch } from "vue";
import { ArrowRight, Pause, Play, SkipForward, SlidersHorizontal, X } from "lucide-vue-next";
import CitationWalkGraph from "./CitationWalkGraph.vue";
import { explainPaper, readingOrderSummary } from "./readingOrderExplanation";
import {
  blendedOrder,
  edgeEvidence,
  moveReader,
  percent,
  prepareModel,
  propagate,
  sample,
  TOLERANCE,
  type ReaderMove,
  type WalkModel,
} from "./citationWalkModel";

const props = withDefaults(
  defineProps<{
    payload: unknown;
    initialPaperId?: string | null;
    active?: boolean;
    simulationOpen?: boolean;
    inListRow?: boolean;
  }>(),
  { active: true, simulationOpen: false, inListRow: false },
);
const emit = defineEmits<{
  "update:simulationOpen": [open: boolean];
  select: [id: string];
  close: [];
}>();
const model = shallowRef<WalkModel | null>(null);
const problem = ref("");
const idPrefix = useId();
const simulationId = idPrefix + "-graph";
const evidenceId = idPrefix + "-data";
const optionsId = idPrefix + "-settings";
const selectedIndex = ref(0);
const followReader = ref(false);
const full = ref(false);
const mode = ref<"probability" | "reader">("probability");
const readerMode = computed(() => mode.value === "reader");
const vector = shallowRef<number[]>([]);
const iteration = ref(0);
const delta = ref<number | null>(null);
const settled = ref(false);
const reader = ref(0);
const steps = ref(0);
const visits = shallowRef<number[]>([]);
const history = shallowRef<ReaderMove[]>([]);
const chosenStart = ref(false);
const speed = ref(1);
const playing = ref(false);
const optionsOpen = ref(false);
const dataOpen = ref(false);
let timer: ReturnType<typeof setInterval> | null = null;

function pause() {
  if (timer !== null) clearInterval(timer);
  timer = null;
  playing.value = false;
}
function initialPaper(m: WalkModel) {
  const explicit = m.nodes.findIndex((p) => p.id === props.initialPaperId);
  if (explicit >= 0) return explicit;
  const example = readingOrderSummary(m.data).example ?? m.nodes[m.order[0]];
  return m.nodes.indexOf(example);
}
function inspect(index: number) {
  pause();
  followReader.value = false;
  if (selectedIndex.value !== index) dataOpen.value = false;
  selectedIndex.value = index;
}
function selectPaper(id: string) {
  const index = model.value?.nodes.findIndex((node) => node.id === id) ?? -1;
  if (index >= 0) inspect(index);
}
defineExpose({ selectPaper });
function resetPropagation(m: WalkModel) {
  vector.value = [...m.prior];
  iteration.value = 0;
  delta.value = null;
  settled.value = false;
}
function resetReader(m: WalkModel, start?: number) {
  reader.value = start ?? sample(m.prior);
  const counts = Array(m.nodes.length).fill(0);
  counts[reader.value] = 1;
  visits.value = counts;
  steps.value = 0;
  history.value = [];
  chosenStart.value = start !== undefined;
}
watch(
  () => props.payload,
  () => {
    pause();
    model.value = null;
    optionsOpen.value = false;
    dataOpen.value = false;
    problem.value = "";
    try {
      const parsed = prepareModel(props.payload);
      selectedIndex.value = initialPaper(parsed);
      full.value = false;
      mode.value = "probability";
      followReader.value = false;
      resetPropagation(parsed);
      resetReader(parsed);
      model.value = parsed;
    } catch (err) {
      problem.value = err instanceof Error ? err.message : "当前回合的引文数据不可用。";
    }
  },
  { immediate: true },
);
watch(
  () => props.initialPaperId,
  (id) => {
    if (id) selectPaper(id);
  },
);

function advanceProbability() {
  if (!model.value || settled.value) return;
  const result = propagate(model.value, vector.value);
  vector.value = result.next;
  iteration.value++;
  delta.value = result.delta;
  settled.value = result.delta < TOLERANCE || iteration.value >= 200;
  if (settled.value) pause();
}
function advanceReader(count: number) {
  if (!model.value) return;
  const recent = [...history.value];
  const totals = [...visits.value];
  let current = reader.value;
  for (let i = 0; i < count; i++) {
    const move = moveReader(model.value, current);
    current = move.to;
    totals[current]++;
    recent.push(move);
    if (recent.length > 4) recent.shift();
  }
  visits.value = totals;
  reader.value = current;
  followReader.value = true;
  steps.value += count;
  history.value = recent;
}
function tick() {
  if (readerMode.value) advanceReader(1);
  else advanceProbability();
}
function step() {
  pause();
  tick();
}
function startPlaying() {
  pause();
  playing.value = true;
  timer = setInterval(tick, (readerMode.value ? 1150 : 650) / speed.value);
}
function togglePlay() {
  if (playing.value) pause();
  else startPlaying();
}
watch(speed, () => {
  if (playing.value) startPlaying();
});
watch(
  () => props.active && props.simulationOpen,
  (visible) => {
    if (!visible) {
      pause();
      optionsOpen.value = false;
    }
  },
);
function reset() {
  pause();
  if (!model.value) return;
  if (readerMode.value) {
    resetReader(model.value);
    followReader.value = true;
  } else {
    resetPropagation(model.value);
  }
}
function switchMode(next: "reader" | "probability") {
  pause();
  mode.value = next;
  followReader.value = next === "reader";
}
function finish() {
  pause();
  while (model.value && !settled.value) advanceProbability();
}
function fastWalk() {
  pause();
  advanceReader(1000);
}
function startHere() {
  pause();
  if (!model.value) return;
  mode.value = "reader";
  followReader.value = true;
  resetReader(model.value, selectedIndex.value);
}
function onVisibility() {
  if (document.hidden) pause();
}
onMounted(() => document.addEventListener("visibilitychange", onVisibility));
onBeforeUnmount(() => {
  pause();
  document.removeEventListener("visibilitychange", onVisibility);
});

const paper = computed(() => model.value?.nodes[selectedIndex.value]);
watch(
  () => paper.value?.id,
  (id) => {
    if (id) emit("select", id);
  },
  { immediate: true },
);
const explanation = computed(() =>
  model.value && paper.value ? explainPaper(model.value.data, paper.value) : null,
);
const conciseEvidence = computed(() => {
  const m = model.value;
  const detail = explanation.value;
  if (!m || !detail) return "";
  const source = detail.source;
  if (!source) return detail.evidence;
  const edge = m.incoming[selectedIndex.value].find((edge) => m.nodes[edge.i].id === source.id);
  if (!edge) return detail.evidence;
  return edge.direct
    ? `《${source.title}》直接引用了这篇论文。`
    : `这篇论文与《${source.title}》有 ${edge.shared} 篇相同的参考文献。`;
});
const graphFocus = computed(() =>
  readerMode.value && followReader.value ? reader.value : selectedIndex.value,
);
const last = computed(() => history.value[history.value.length - 1] ?? null);
const absoluteVisits = computed(() => steps.value + 1);
const leaders = computed(
  () =>
    model.value?.order
      .filter((i) => visits.value[i] > 0)
      .sort((a, b) => visits.value[b] - visits.value[a])
      .slice(0, 3) ?? [],
);
const finalScore = computed(() => {
  if (!model.value || !paper.value) return 0;
  const share = model.value.data.graph_share;
  return (1 - share) * paper.value.prior + share * paper.value.stationary;
});
const replayRank = computed(() => {
  if (!model.value || !settled.value) return null;
  return blendedOrder(model.value, vector.value).indexOf(selectedIndex.value) + 1;
});
const pathRows = computed(() => {
  const m = model.value;
  if (!m) return [];
  return m.incoming[selectedIndex.value]
    .map((edge) => {
      const mass = readerMode.value ? m.nodes[edge.i].stationary : vector.value[edge.i];
      return { edge, flow: m.data.walk_probability * mass * edge.probability };
    })
    .sort((a, b) => b.flow - a.flow)
    .slice(0, 3);
});
const availableEdges = computed(() => {
  const m = model.value;
  if (!m) return "";
  const incoming = m.incoming[selectedIndex.value].length,
    outgoing = m.outgoing[selectedIndex.value].length;
  if (!incoming && !outgoing) return "没有入边或出边，保留无图融合名次。";
  if (!outgoing) return "有入边但没有出边，下一步全部概率按主题先验分配。";
  return `有 ${incoming} 条入边、${outgoing} 条出边。出边按权重归一化。`;
});
const eventTitle = computed(() => {
  if (!readerMode.value) return (settled.value ? "已到稳态 · " : "迭代 ") + iteration.value + " 轮";
  if (!last.value) return "读者起点";
  const names = { edge: "沿引文关系移动", restart: "按主题重新出发", dangling: "无出边，重新出发" };
  return "第 " + steps.value.toLocaleString() + " 步 · " + names[last.value.kind];
});
const eventDetail = computed(() => {
  const m = model.value;
  if (!m) return "";
  if (!readerMode.value) {
    if (iteration.value === 0) return "从各篇论文的主题相关度出发，沿引文分配访问概率。";
    if (settled.value) return "所有候选的访问概率已收敛。";
    return `本轮已按引文关系更新全部 ${m.nodes.length} 篇论文的访问概率。`;
  }
  const move = last.value;
  if (!move)
    return (
      (chosenStart.value ? "从你选的论文出发" : "按主题匹配抽取起点") +
      "，读者现在停在第 " +
      m.nodes[reader.value].final_rank +
      " 名《" +
      m.nodes[reader.value].title +
      "》。"
    );
  const from = m.nodes[move.from].final_rank,
    to = m.nodes[move.to].final_rank;
  if (move.kind === "edge" && move.edge) {
    const relation = move.edge.direct ? "沿参考文献" : "沿共同参考文献形成的连接";
    return `从第 ${from} 名${relation}读到第 ${to} 名《${m.nodes[move.to].title}》。`;
  }
  const cause = move.kind === "dangling" ? "没有可以沿用的连接" : "这次按主题重新选文";
  return `从第 ${from} 名出发，${cause}，读者来到第 ${to} 名《${m.nodes[move.to].title}》。`;
});
const visitedRanks = computed(() => {
  if (!model.value || !history.value.length) return "";
  const chain = [history.value[0].from, ...history.value.map((m) => m.to)];
  return chain.map((i) => model.value!.nodes[i].final_rank).join(" › ");
});
</script>

<template>
  <section class="citation-walk" data-testid="citation-walk" aria-label="论文排序依据">
    <p v-if="!model || !paper || !explanation" role="status">{{ problem }}</p>
    <template v-else>
      <div class="detail-header">
        <div class="detail-ranks">
          <h3 data-testid="walk-paper-title" :class="{ 'sr-only': inListRow }">{{ paper.title }}</h3>
          <ol class="rank-path" data-testid="walk-rank-change" aria-label="名次变化">
            <li>
              原序 <strong>{{ paper.source_rank }}</strong>
            </li>
            <li>
              <ArrowRight aria-hidden="true" />结合文本 <strong>{{ paper.fusion_rank }}</strong>
            </li>
            <li>
              <ArrowRight aria-hidden="true" />加入引用 <strong>{{ paper.final_rank }}</strong>
            </li>
          </ol>
        </div>
        <button
          type="button"
          class="icon-button close-detail"
          data-testid="walk-close"
          aria-label="收起论文详情"
          title="收起论文详情"
          @click="emit('close')"
        >
          <X :size="15" />
        </button>
      </div>
      <p class="rationale" data-testid="walk-rationale">{{ conciseEvidence }}</p>
      <div class="detail-actions">
        <button
          type="button"
          class="text-action"
          data-testid="walk-simulation-toggle"
          :aria-controls="simulationId"
          :aria-expanded="simulationOpen"
          @click="emit('update:simulationOpen', !simulationOpen)"
        >
          {{ simulationOpen ? "收起引文图" : "查看引文图" }}
        </button>
        <button
          type="button"
          class="text-action secondary"
          data-testid="walk-evidence"
          :aria-controls="evidenceId"
          :aria-expanded="dataOpen"
          @click="dataOpen = !dataOpen"
        >
          {{ dataOpen ? "收起数据" : "查看数据" }}
        </button>
      </div>

      <section v-if="simulationOpen" :id="simulationId" class="simulation" aria-label="随机游走">
        <div class="toolbar">
          <div class="modes" role="group" aria-label="演示模式">
            <button
              type="button"
              data-testid="walk-probability"
              :aria-pressed="!readerMode"
              @click="switchMode('probability')"
            >
              访问概率
            </button>
            <button
              type="button"
              data-testid="walk-reader"
              :aria-pressed="readerMode"
              @click="switchMode('reader')"
            >
              读者路径
            </button>
          </div>
          <div class="transport" role="group" aria-label="播放控制">
            <button
              type="button"
              class="button compact play"
              data-testid="walk-play"
              :disabled="!readerMode && settled"
              @click="togglePlay"
            >
              <component :is="playing ? Pause : Play" :size="13" aria-hidden="true" />{{
                playing ? "暂停" : "播放"
              }}
            </button>
            <button
              type="button"
              class="button compact"
              data-testid="walk-step"
              :disabled="!readerMode && settled"
              @click="step"
            >
              <SkipForward :size="13" aria-hidden="true" />单步
            </button>
            <button
              type="button"
              class="icon-button"
              data-testid="walk-options"
              aria-label="图与播放设置"
              title="图与播放设置"
              :aria-controls="optionsId"
              :aria-expanded="optionsOpen"
              @click="optionsOpen = !optionsOpen"
            >
              <SlidersHorizontal :size="15" aria-hidden="true" />
            </button>
          </div>
        </div>
        <div :id="optionsId" class="graph-settings" :hidden="!optionsOpen">
          <div class="settings-line">
            <span class="setting-label">范围</span>
            <div class="modes" role="group" aria-label="图的范围">
              <button type="button" data-testid="walk-local" :aria-pressed="!full" @click="full = false">
                邻域
              </button>
              <button type="button" data-testid="walk-all" :aria-pressed="full" @click="full = true">
                全图
              </button>
            </div>
            <label class="speed-label"
              >速度
              <select v-model.number="speed" data-testid="walk-speed" aria-label="播放速度">
                <option :value="0.5">0.5×</option>
                <option :value="1">1×</option>
                <option :value="2">2×</option>
              </select>
            </label>
          </div>
          <label class="settings-line paper-select"
            >论文
            <select
              :value="selectedIndex"
              data-testid="walk-choose"
              aria-label="选择候选论文"
              @change="inspect(Number(($event.target as HTMLSelectElement).value))"
            >
              <option v-for="i in model.order" :key="model.nodes[i].id" :value="i">
                {{ model.nodes[i].final_rank }} · {{ model.nodes[i].title }}
              </option>
            </select>
          </label>
          <div class="settings-line">
            <button type="button" class="text-action" data-testid="walk-start-here" @click="startHere">
              从此篇出发
            </button>
            <button
              v-if="readerMode"
              type="button"
              class="text-action"
              data-testid="walk-fast"
              @click="fastWalk"
            >
              快走 1000 步
            </button>
            <button
              v-else
              type="button"
              class="text-action"
              data-testid="walk-finish"
              :disabled="settled"
              @click="finish"
            >
              到稳态
            </button>
            <button type="button" class="text-action secondary" data-testid="walk-reset" @click="reset">
              复位
            </button>
          </div>
        </div>
        <CitationWalkGraph
          :model="model"
          :active="graphFocus"
          :full="full"
          :reader-mode="readerMode"
          :vector="vector"
          :reader="reader"
          :move="last"
          :step="steps"
          @select="inspect"
        />
        <p class="step-status" data-testid="walk-event" role="status" :aria-live="playing ? 'off' : 'polite'">
          <strong>{{ eventTitle }}</strong> {{ eventDetail }}
        </p>
      </section>

      <section
        v-if="dataOpen"
        :id="evidenceId"
        class="data-pane"
        data-testid="walk-evidence-panel"
        aria-label="排序数据"
      >
        <p data-testid="walk-decision">{{ explanation.ranking }}</p>
        <p v-if="explanation.otherEvidence">{{ explanation.otherEvidence }}</p>
        <dl class="metrics" data-testid="walk-metrics">
          <div>
            <dt>主题起始概率</dt>
            <dd>{{ percent(paper.prior) }}</dd>
          </div>
          <div v-if="!readerMode">
            <dt>当前访问概率</dt>
            <dd>{{ percent(vector[selectedIndex]) }}</dd>
          </div>
          <div>
            <dt>稳态概率</dt>
            <dd>{{ percent(paper.stationary) }}</dd>
          </div>
          <div>
            <dt>综合得分</dt>
            <dd>{{ percent(finalScore) }}</dd>
          </div>
        </dl>
        <p>
          文本相关度第 {{ paper.text_rank }} 名。起始概率和稳态概率在最终得分中分别占
          {{ Math.round((1 - model.data.graph_share) * 100) }}% 和
          {{ Math.round(model.data.graph_share * 100) }}%。{{ availableEdges }}
        </p>
        <p v-if="replayRank !== null && !readerMode">
          稳态重算为第 {{ replayRank }} 名，本轮概率变化总量为 {{ delta?.toExponential(2) }}。
        </p>
        <section v-if="pathRows.length">
          <h4>传入概率最高的论文</h4>
          <ul class="sources">
            <li v-for="row in pathRows" :key="row.edge.i">
              <button type="button" class="text-action" @click="inspect(row.edge.i)">
                {{ model.nodes[row.edge.i].title }}
              </button>
              <span
                >{{ edgeEvidence(row.edge) }} · 沿边时选中概率 {{ percent(row.edge.probability) }} ·
                {{ readerMode ? "稳态" : "本轮" }}传入 {{ percent(row.flow) }}</span
              >
            </li>
          </ul>
        </section>
        <section v-if="readerMode" data-testid="walk-visit-details">
          <h4>
            访问记录 <span data-testid="walk-visit-total">共 {{ absoluteVisits.toLocaleString() }} 次</span>
          </h4>
          <p>
            读到所选论文 {{ visits[selectedIndex] }} 次，占
            {{ percent(visits[selectedIndex] / absoluteVisits) }}。 有出边时沿边行走的概率为
            {{ Math.round(model.data.walk_probability * 100) }}%，其余时候按主题重新出发。
          </p>
          <p v-if="visitedRanks">最近经过的名次为 {{ visitedRanks }}。</p>
          <ul class="sources">
            <li v-for="i in leaders" :key="model.nodes[i].id">
              <button type="button" class="text-action" @click="inspect(i)">
                {{ model.nodes[i].title }}
              </button>
              <span>{{ visits[i] }} 次 · {{ percent(visits[i] / absoluteVisits) }}</span>
            </li>
          </ul>
        </section>
      </section>
    </template>
  </section>
</template>

<style scoped>
.citation-walk {
  box-sizing: border-box;
  min-width: 0;
  max-width: 100%;
  padding: 9px 12px;
  container-type: inline-size;
  color: var(--text);
}
.citation-walk :is(h3, h4, p, ol, ul, dl, dd) {
  margin: 0;
}
.citation-walk :is(button, select) {
  font: inherit;
  cursor: pointer;
}
.citation-walk :is(button, select):focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}
.citation-walk button:disabled {
  opacity: 0.48;
  cursor: default;
}
.sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  padding: 0;
  margin: -1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
.detail-header,
.rank-path,
.rank-path li,
.detail-actions,
.toolbar,
.modes,
.transport,
.settings-line,
.speed-label,
.metrics {
  display: flex;
  align-items: center;
}
.detail-header {
  justify-content: space-between;
  gap: 8px;
}
.detail-ranks {
  min-width: 0;
}
.detail-ranks h3:not(.sr-only) {
  margin-bottom: 5px;
  font-size: 0.9rem;
  line-height: 1.4;
  overflow-wrap: anywhere;
}
.rank-path {
  flex-wrap: wrap;
  gap: 3px 8px;
  list-style: none;
  padding: 0;
  font-size: 0.78rem;
}
.rank-path li {
  gap: 4px;
  color: var(--text-soft);
}
.rank-path svg {
  width: 11px;
  height: 11px;
  margin-right: 2px;
  color: var(--text-faint);
}
.rank-path strong {
  color: var(--text);
  font-variant-numeric: tabular-nums;
}
.rank-path li:last-child strong {
  color: var(--accent);
}
.citation-walk .rationale {
  margin: 3px 0 2px;
  color: var(--text-soft);
  font-size: 0.8rem;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
.detail-actions {
  gap: 14px;
}
.citation-walk .text-action,
.citation-walk .icon-button {
  border: 0;
  border-radius: 4px;
  background: transparent;
  color: var(--accent);
  font-size: 0.77rem;
  line-height: 1.5;
}
.citation-walk .text-action {
  padding: 3px 0;
  text-align: left;
}
.citation-walk .text-action:hover {
  text-decoration: underline;
}
.citation-walk .secondary,
.citation-walk .icon-button {
  color: var(--text-soft);
}
.citation-walk .icon-button {
  flex: none;
  display: grid;
  place-items: center;
  width: 28px;
  height: 28px;
  padding: 0;
}
.citation-walk .icon-button:hover,
.icon-button[aria-expanded="true"] {
  background: var(--accent-soft);
  color: var(--accent);
}
.simulation,
.data-pane {
  margin-top: 7px;
  padding-top: 8px;
  border-top: 1px solid var(--border);
}
.toolbar,
.settings-line,
.metrics {
  flex-wrap: wrap;
}
.toolbar {
  justify-content: space-between;
  gap: 5px 10px;
  margin-bottom: 6px;
}
.modes {
  gap: 2px;
  padding: 2px;
  border-radius: 7px;
  background: var(--surface-muted);
}
.modes button {
  border: 0;
  border-radius: 5px;
  padding: 4px 8px;
  background: transparent;
  color: var(--text-soft);
  font-size: 0.76rem;
  min-height: 26px;
}
.modes button[aria-pressed="true"] {
  background: var(--surface-strong);
  color: var(--accent);
  font-weight: 650;
  box-shadow: 0 1px 3px var(--border-strong);
}
.transport {
  gap: 4px;
}
.transport .button.compact {
  width: auto;
  min-height: 28px;
  padding: 3px 7px;
  gap: 4px;
  border-radius: 6px;
  font-size: 0.77rem;
}
.transport .play {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--surface-strong);
}
.graph-settings {
  margin: 2px 0 8px;
  padding: 7px 9px;
  border-radius: 6px;
  background: var(--surface-muted);
}
.settings-line,
.speed-label {
  gap: 6px 10px;
  color: var(--text-soft);
  font-size: 0.77rem;
}
.settings-line + .settings-line {
  margin-top: 4px;
}
.settings-line select {
  width: auto;
  min-width: 0;
  max-width: 100%;
  height: 29px;
  padding: 2px 5px;
  border: 1px solid var(--border);
  border-radius: 5px;
  background: var(--surface-strong);
  color: var(--text);
}
.speed-label {
  margin-left: auto;
}
.paper-select select {
  flex: 1;
}
.citation-walk .step-status {
  margin-top: 5px;
  font-size: 0.78rem;
  line-height: 1.5;
  color: var(--text-soft);
  overflow-wrap: anywhere;
}
.step-status strong {
  padding-right: 4px;
  color: var(--accent);
}
.data-pane {
  color: var(--text-soft);
  font-size: 0.77rem;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
.data-pane p + p,
.data-pane h4 {
  margin-top: 5px;
}
.data-pane h4 {
  color: var(--text);
  font: inherit;
  font-weight: 650;
}
.data-pane h4 span {
  margin-left: 4px;
  color: var(--text-soft);
  font-weight: 400;
}
.metrics {
  gap: 4px 14px;
  padding: 5px 0;
}
.metrics div {
  display: flex;
  align-items: baseline;
  gap: 4px;
}
.metrics dd {
  font-weight: 650;
  color: var(--text);
  font-variant-numeric: tabular-nums;
}
.sources {
  list-style: none;
  padding: 0;
}
.sources li {
  display: grid;
  justify-items: start;
  margin-top: 2px;
}
.sources span {
  font-size: 0.73rem;
}
@container (max-width: 410px) {
  .toolbar {
    gap: 4px;
  }
  .modes button {
    min-height: 31px;
    padding-inline: 5px;
  }
  .transport .button.compact {
    min-height: 31px;
    padding-inline: 6px;
  }
  .icon-button {
    width: 25px;
  }
}
@media (max-width: 640px) {
  .citation-walk {
    padding: 7px 8px;
  }
}
</style>
