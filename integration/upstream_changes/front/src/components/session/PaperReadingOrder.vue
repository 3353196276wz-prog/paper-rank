<script setup lang="ts">
import { computed, ref, useId, watch } from "vue";
import type { ComponentPublicInstance } from "vue";
import type { WalkData } from "./citationWalkModel";
import { readingOrderSummary } from "./readingOrderExplanation";

const props = defineProps<{ data: WalkData; sample: boolean; expandedPaperId?: string }>();
const emit = defineEmits<{ explain: [id: string]; detailAnchor: [anchor: HTMLElement | null] }>();
const firstPageSize = 5;
const selected = computed(() => readingOrderSummary(props.data).selected);
const showAll = ref(false);
const listId = useId();
const visible = computed(() => showAll.value ? selected.value : selected.value.slice(0, firstPageSize));
watch(() => props.data, () => { showAll.value = false; });

function publishAnchor(node: Element | ComponentPublicInstance | null) {
  emit("detailAnchor", node instanceof HTMLElement ? node : null);
}
</script>

<template>
  <section class="reading-order" data-testid="reading-order">
    <header class="reading-heading">
      <h3>{{ sample ? "FewRel 先读清单" : "先读清单" }}</h3>
      <span data-testid="reading-summary">{{ data.nodes.length }} 篇中选 {{ selected.length }} 篇</span>
      <small v-if="selected.length" class="reading-hint">点题名看原因</small>
    </header>

    <div v-if="selected.length" data-testid="reading-list">
      <ol :id="listId" class="reading-list" data-testid="walk-ranking" aria-label="先读顺序">
        <li v-for="paper in visible" :key="paper.id">
          <button
            type="button"
            :data-reading-paper="paper.id"
            :aria-expanded="expandedPaperId === paper.id"
            :aria-controls="expandedPaperId === paper.id ? 'citation-walk-panel' : undefined"
            :aria-label="`先读第 ${paper.final_rank} 名，${paper.title}，原第 ${paper.source_rank} 名，排序原因`"
            @click="emit('explain', paper.id)"
          >
            <span class="reading-number">{{ paper.final_rank }}</span>
            <span class="reading-title">{{ paper.title }}</span>
            <span v-if="paper.source_rank > selected.length" class="original-rank">原第 {{ paper.source_rank }} 名</span>
          </button>
          <div v-if="expandedPaperId === paper.id" :ref="publishAnchor" data-reading-detail-anchor></div>
        </li>
      </ol>
      <button
        v-if="selected.length > firstPageSize"
        type="button"
        class="reading-more"
        data-testid="reading-show-all"
        :aria-controls="listId"
        :aria-expanded="showAll"
        @click="showAll = !showAll"
      >{{ showAll ? "收起更多" : "查看其余 " + (selected.length - firstPageSize) + " 篇" }}</button>
    </div>
  </section>
</template>

<style scoped>
.reading-order {
  min-width: 0;
  padding: 10px 14px;
}
.reading-heading {
  display: flex;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 3px 10px;
  color: var(--text-soft);
  font-size: .77rem;
}
.reading-heading h3 {
  margin: 0;
  color: var(--text);
  font-size: .91rem;
  font-weight: 650;
}
.reading-hint {
  margin-inline-start: auto;
  font-size: inherit;
}
.reading-list {
  margin: 5px 0 0;
  padding: 0;
  list-style: none;
}
.reading-list li + li {
  border-top: 1px solid var(--border);
}
button {
  border: 0;
  border-radius: 5px;
  background: transparent;
  color: inherit;
  font: inherit;
  cursor: pointer;
}
button:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 1px;
}
.reading-list li > button {
  display: grid;
  grid-template-columns: 1.2rem minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 7px;
  width: 100%;
  padding: 6px 2px;
  text-align: left;
  font-size: .82rem;
  line-height: 1.45;
}
.reading-list li > button:hover,
.reading-list li > button[aria-expanded="true"] {
  background: var(--accent-soft);
}
.reading-title {
  color: var(--text);
  font-weight: 550;
  overflow-wrap: anywhere;
}
.reading-list li > button:focus-visible .reading-title,
.reading-list li > button:hover .reading-title {
  color: var(--accent);
}
.reading-number, .original-rank {
  color: var(--text-soft);
  font-variant-numeric: tabular-nums;
}
.reading-number { text-align: center; }
.original-rank {
  font-size: .76rem;
  white-space: nowrap;
}
.reading-more {
  margin-top: 3px;
  padding: 3px 2px;
  color: var(--accent);
  font-size: .78rem;
}
.reading-more:hover { text-decoration: underline; }
@media (max-width: 640px) {
  .reading-order { padding: 8px; }
  .reading-heading { gap: 2px 7px; }
  .reading-list li > button { gap: 4px; }
}
</style>
