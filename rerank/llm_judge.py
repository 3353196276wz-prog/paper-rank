"""LLM keep-filter lane: the upstream Paper-Agent semantic filter, judged batch by batch.

Upstream (src/graph/search_node.py, revision b0a04dda) shows the LLM batches of candidates as
"[i] title / abstract[:1000]" under SEARCH_RELEVANCE_FILTER_PROMPT, parses a JSON array of the
indices to keep, and keeps those papers in their original order. config/system.yaml sets
search.filter_batch_size: 20. System prompt and message layout are copied verbatim, so this lane
measures the LLM judgement the original system actually relies on.

Judgements are cached per batch content, so the benchmark never needs an LLM key to re-run.
Three ways to fill the cache:
  agent  `python -m rerank.llm_judge emit` writes self-describing task files; any LLM or agent
         answers them into cache/llm/answers/, then `python -m rerank.llm_judge ingest` validates.
  api    `python -m rerank.llm_judge api` calls an OpenAI-compatible endpoint
         (RERANK_LLM_BASE_URL, RERANK_LLM_API_KEY, RERANK_LLM_MODEL) and records its token usage.
  none   the benchmark uses whatever is cached and reports what is still missing.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "rerank" / "cache" / "llm"
JUDGMENTS = WORK / "judgments.json"
TASKS = WORK / "tasks"
ANSWERS = WORK / "answers"

SYSTEM_PROMPT = """你是一个论文相关性判断助手。你的任务是根据用户的研究主题，判断一批论文是否与主题真正相关。

判断时要看论文的实际研究内容，不要只依赖字面关键词。例如用户搜索"机器学习"时，
研究 transformer、神经网络训练的论文同样属于机器学习领域，应当保留。

相关性判断标准（满足任意一条就保留）：
- 论文主题与研究主题直接相关（例如专门研究该主题、技术或对象）；
- 论文属于同一研究领域（例如相关技术、方法的扩展或应用研究）；
- 论文涉及用户主题里提到的对象、方法或应用场景。

实体消歧（优先于以上标准）：主题中的产品名、型号、代号必须整体匹配才算相关。
仅出现相同字符组合但属于不同领域术语的，判为无关。例如搜 "Kimi K3"（大模型产品）时，
研究 "K3 surfaces"（K3 曲面，代数几何概念）的论文虽然包含 K3 字样，但研究对象完全不同，必须丢弃。

宁可多保留，也不要漏掉可能相关的论文。

请只输出一个 JSON 数组，包含所有相关论文的索引，例如 [0, 3]。如果一篇都不相关，输出 []。
不要输出任何解释文字或 Markdown 代码块。"""

BATCH_SIZE = 20
ABSTRACT_CHARS = 1000
AGENT_JUDGE = {"mode": "agent", "model": "GLM-5.4", "harness": "ZCode sub-agent"}

TASK_HEADER = """# 论文相关性判定任务

下面有 {count} 个互相独立的批次，每个批次是一组候选论文的标题和摘要。请对每个批次，严格按照
「系统提示词」里的判断标准，找出与主题相关的论文序号。

规则：
1. 每个批次独立判断：只和同批次内的论文比较，不要参考其他批次，也不要为了各批保留比例一致而调整。
2. 用 Write 工具把结果写入文件：{answer}
3. 每个批次写一行，格式为「批次ID + 一个制表符 + JSON 数组」，数组内是保留的序号（升序），例如：
   b01\t[0, 3, 17]
4. 一个都不相关就写 []。除这些行以外不要写任何其他内容。
5. 只允许读取本文件、写入上面的结果文件。不要读取项目里的其他任何文件或目录，不要运行命令，不要联网。

## 系统提示词

{system}
"""


def user_prompt(topic, batch):
    lines = [
        f"[{index}] {(paper.get('title') or '').strip()}\n    {(paper.get('abstract') or '').strip()[:ABSTRACT_CHARS]}"
        for index, paper in enumerate(batch)
    ]
    return f"用户研究主题：{topic}\n\n以下是候选论文的标题和摘要：\n\n" + "\n".join(lines)


def messages(topic, batch):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(topic, batch)}]


def parse_keep(content, size):
    """Upstream's parser: the first [digits, commas, spaces] bracket. None when there is no such array."""
    match = re.search(r"\[[\d,\s]*\]", content or "")
    if not match:
        return None
    try:
        indices = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    return sorted({i for i in indices if isinstance(i, int) and 0 <= i < size})


_ENCODER = None


def count_tokens(text):
    """cl100k_base as a stand-in for the judging model's tokenizer; see the cost note in the report."""
    global _ENCODER
    if _ENCODER is None:
        try:
            import tiktoken
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER = False
    if _ENCODER:
        return len(_ENCODER.encode(text))
    wide = sum(1 for ch in text if "\u3000" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef")
    return int(0.3 * (len(text) - wide) + 0.6 * wide + 0.999)


def plan(topic, docs, cascade_order=None, top=20):
    """Every batch the comparison needs for one pool.

    kind "pure":    all candidates in source order, BATCH_SIZE per call – what upstream spends.
    kind "cascade": only the statistical top-K in statistical order – what the hybrid spends.
    """
    batches = []

    def add(kind, indices):
        selected = [docs[i] for i in indices]
        ids = [str(d.get("id")) for d in selected]
        payload = messages(topic, selected)
        batches.append({
            "kind": kind, "indices": indices, "ids": ids, "prompt": payload[1]["content"],
            "uid": hashlib.sha256((topic + "\n" + "\n".join(ids)).encode("utf-8")).hexdigest()[:16],
            "prompt_sha256": hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest(),
            "prompt_tokens": sum(count_tokens(m["content"]) for m in payload),
        })

    for start in range(0, len(docs), BATCH_SIZE):
        add("pure", list(range(start, min(start + BATCH_SIZE, len(docs)))))
    if cascade_order:
        add("cascade", list(cascade_order[:top]))
    return batches


def load():
    if JUDGMENTS.is_file():
        return json.loads(JUDGMENTS.read_text(encoding="utf-8"))
    return {"meta": {"upstream_revision": "b0a04dda21d2c45218518512eaba8395852520ef",
                     "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
                     "batch_size": BATCH_SIZE, "abstract_chars": ABSTRACT_CHARS}, "batches": {}}


def save(cache):
    WORK.mkdir(parents=True, exist_ok=True)
    tmp = JUDGMENTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(JUDGMENTS)


def missing(batches, cache):
    return [b for b in batches if b["uid"] not in cache["batches"]]


def chunk(batches, limit):
    groups, size = [], 0
    for batch in batches:
        count = len(batch["indices"])
        if groups and size + count > limit:
            groups.append([])
            size = 0
        if not groups:
            groups.append([])
        groups[-1].append(batch)
        size += count
    return groups


def emit(plans, cache, per_task=150, force=False):
    """One self-describing task file per (query, group of batches) for everything not cached yet."""
    TASKS.mkdir(parents=True, exist_ok=True)
    ANSWERS.mkdir(parents=True, exist_ok=True)
    written = []
    for query_id, batches in plans:
        todo = list(batches) if force else missing(batches, cache)
        if not todo:
            continue
        groups = chunk(todo, per_task)
        for number, group in enumerate(groups, 1):
            stem = f"{query_id}-{number}" if len(groups) > 1 else query_id
            sections = [TASK_HEADER.format(count=len(group), answer=(ANSWERS / f"{stem}.txt").as_posix(),
                                           system=SYSTEM_PROMPT)]
            mapping = {}
            for position, batch in enumerate(group, 1):
                mapping[f"b{position:02d}"] = batch["uid"]
                sections.append(f"\n## 批次 b{position:02d}\n\n{batch['prompt']}\n")
            (TASKS / f"{stem}.plan.json").write_text(json.dumps(mapping, indent=1), encoding="utf-8")
            (TASKS / f"{stem}.md").write_text("\n".join(sections), encoding="utf-8")
            written.append(f"{stem}.md")
    return written


def ingest(plans, cache, judge):
    """Validate answer files and store judgements. Returns (stored, problems)."""
    stored, problems = [], []
    for query_id, batches in plans:
        by_uid = {b["uid"]: b for b in batches}
        for answer in sorted(ANSWERS.glob(f"{query_id}*.txt")) if ANSWERS.is_dir() else []:
            plan_file = TASKS / f"{answer.stem}.plan.json"
            if not plan_file.is_file():
                problems.append(f"{answer.name}: no plan file")
                continue
            lines = {}
            for line in answer.read_text(encoding="utf-8-sig").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    lines[parts[0]] = parts[1].strip()
            for key, uid in json.loads(plan_file.read_text(encoding="utf-8")).items():
                batch = by_uid.get(uid)
                raw = lines.get(key)
                keep = parse_keep(raw, len(batch["indices"])) if raw is not None and batch else None
                if keep is None:
                    problems.append(f"{answer.name} {key}: " + ("no answer line" if raw is None else "unparsable array"))
                    continue
                cache["batches"][uid] = {
                    "query_id": query_id, "kind": batch["kind"], "ids": batch["ids"], "keep": keep, "raw": raw,
                    "judge": judge, "judged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "prompt_sha256": batch["prompt_sha256"],
                }
                stored.append(f"{query_id}/{key}")
    return stored, problems


def call_api(payload, settings):
    request = urllib.request.Request(
        settings["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps({"model": settings["model"], "temperature": 0, "messages": payload}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {settings['api_key']}"},
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.load(response)
            return {"raw": data["choices"][0]["message"]["content"],
                    "judge": {"mode": "api", "model": settings["model"], "usage": data.get("usage") or {}}}
        except (urllib.error.URLError, TimeoutError, OSError, KeyError, IndexError):
            if attempt == 5:
                raise
            time.sleep(4 * 2 ** attempt)


def judge_api(plans, docs_by_query, cache):
    settings = {
        "base_url": os.environ.get("RERANK_LLM_BASE_URL", "https://api.deepseek.com/v1"),
        "api_key": os.environ.get("RERANK_LLM_API_KEY"),
        "model": os.environ.get("RERANK_LLM_MODEL", "deepseek-chat"),
    }
    if not settings["api_key"]:
        raise SystemExit("Set RERANK_LLM_API_KEY (and optionally RERANK_LLM_BASE_URL / RERANK_LLM_MODEL).")
    for query_id, batches in plans:
        topic = docs_by_query[query_id]["topic"]
        for batch in missing(batches, cache):
            result = call_api(messages(topic, [docs_by_query[query_id]["docs"][i] for i in batch["indices"]]), settings)
            keep = parse_keep(result["raw"], len(batch["indices"]))
            if keep is None:
                print(f"  unparsable answer for {query_id}; whole batch kept, as upstream does")
                keep = list(range(len(batch["indices"])))
            cache["batches"][batch["uid"]] = {
                "query_id": query_id, "kind": batch["kind"], "ids": batch["ids"], "keep": keep,
                "raw": result["raw"], "judge": result["judge"],
                "judged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "prompt_sha256": batch["prompt_sha256"],
            }
            save(cache)


def status(plans, cache):
    todo = [b for _, batches in plans for b in missing(batches, cache)]
    total = sum(len(batches) for _, batches in plans)
    return total - len(todo), total, sum(len(b["indices"]) for b in todo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["emit", "ingest", "api", "status"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--query", help="restrict to one query id")
    parser.add_argument("--judge", default=json.dumps(AGENT_JUDGE, ensure_ascii=False),
                        help='JSON recorded with each judgement, e.g. {"mode":"api","model":"..."}')
    parser.add_argument("--per-task", type=int, default=150, help="candidates per task file")
    parser.add_argument("--force", action="store_true", help="emit every batch, not only the uncached ones")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    from rerank import benchmark

    plans, docs_by_query = benchmark.llm_plans(args.split, only=args.query)
    cache = load()
    if args.action == "emit":
        written = emit(plans, cache, args.per_task, args.force)
        print(f"{len(written)} task file(s): {', '.join(written) or 'none'}")
    elif args.action == "ingest":
        stored, problems = ingest(plans, cache, json.loads(args.judge))
        save(cache)
        print(f"stored {len(stored)} batch judgement(s); {len(problems)} problem(s)")
        for problem in problems:
            print("  ", problem)
    elif args.action == "api":
        judge_api(plans, docs_by_query, cache)
    done, total, candidates = status(plans, cache)
    print(f"judged {done}/{total} batches; {candidates} candidates still waiting")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
