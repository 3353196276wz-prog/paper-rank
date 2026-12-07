"""Citation reranking of the native search pool and recovery of pre-upgrade checkpoints."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys

from src.graph.runtime import WorkflowRuntimeContext
from src.graph.state_models import JsonObject, State
from src.paper_retrieval.models import PaperDocument
from src.repositories.sessions.base import SessionRepository
from src.services.sessions import SessionError


def project_root() -> Path | None:
    configured = os.getenv("PAPER_RANK_ROOT")
    candidates = [Path(configured)] if configured else Path(__file__).resolve().parents
    return next((p for p in candidates if (p / "ranker.py").is_file()), None)


def _ranker():
    root = project_root()
    if root is not None and str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import ranker
    return ranker


def _ranking_document(row: JsonObject) -> JsonObject:
    metadata = row.get("metadata") or {}
    references = metadata.get("referenced_works")
    work_id = metadata.get("openalex_id")
    if not isinstance(work_id, str) and (row.get("url") or "").startswith("https://openalex.org/W"):
        work_id = row["url"]
    return {
        "id": row.get("paperId") or row["id"], "title": row["title"], "abstract": row.get("abstract"),
        "openalex_id": work_id if isinstance(work_id, str) else None,
        "referenced_works": [
            ref for ref in references if isinstance(ref, str) and ref.strip()
        ] if isinstance(references, list) else [],
    }


def rank_search_candidates(
    topic: str, papers: list[PaperDocument], limit: int
) -> tuple[list[PaperDocument], JsonObject]:
    """Rank all semantically eligible papers, retaining their native metadata and identifiers."""
    candidate_ids = [p.paperId or p.id for p in papers]
    summary = {
        "method": "empty", "candidate_ids": candidate_ids,
        "connected_paper_count": 0, "linked_pair_count": 0,
    }
    if not papers:
        return [], summary

    documents = [_ranking_document(paper.to_dict()) for paper in papers]
    ranking = _ranker().rank(topic, documents, include_baselines=False)
    graph = ranking["details"]["graph"]
    summary.update(
        method="graph" if graph["unique_pairs"] else "fusion",
        connected_paper_count=len(graph["connected"]), linked_pair_count=graph["unique_pairs"],
    )
    return [papers[i] for i in ranking["ranks"]["graph"][:limit]], summary


def _read_search_artifact(repo, session_key, artifact_id, turn_id):
    path = repo.read_artifact_path(session_key, artifact_id)
    if path is None:
        raise ValueError("Missing session artifact")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("turn_id") != turn_id:
        raise ValueError("Mismatched search turn")
    return data


def _replay_search(repo, session_key, turn_id, artifacts):
    manifest_row = next(a for a in reversed(artifacts) if a["artifact_type"] == "paper_search_manifest")
    manifest = _read_search_artifact(repo, session_key, manifest_row["id"], turn_id)
    # Use the exact files committed together by the upstream search sink, including on retries.
    owned = {a["id"]: a["artifact_type"] for a in artifacts}
    refs = {a["artifact_type"]: a["artifact_id"] for a in manifest["artifacts"]}
    inputs = {}
    for kind in ("paper_search_raw_results", "paper_search_ranked_results"):
        artifact_id = refs[kind]
        if owned.get(artifact_id) != kind:
            raise ValueError("Search artifact is outside this session turn")
        inputs[kind] = _read_search_artifact(repo, session_key, artifact_id, turn_id)
    if any(a["topic"] != manifest["topic"] for a in inputs.values()):
        raise ValueError("Mismatched search topics")
    summary = manifest["summary"]
    audit = summary["paper_rank"]
    candidate_ids = audit["candidate_ids"]
    if not isinstance(candidate_ids, list) or len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("Missing or ambiguous candidate order")
    raw = inputs["paper_search_raw_results"]["papers"]
    by_id = {row.get("paperId") or row["id"]: row for row in raw}
    if len(by_id) != len(raw):
        raise ValueError("Ambiguous raw candidate identifiers")
    documents = [_ranking_document(by_id[paper_id]) for paper_id in candidate_ids]
    if any(not isinstance(d["title"], str) or not isinstance(d["abstract"], str) for d in documents):
        raise ValueError("Incomplete text for replay")
    payload = _ranker().walk_payload(manifest["topic"], documents, summary["max_results"])
    chosen = inputs["paper_search_ranked_results"]["selected_papers"]
    chosen_ids = [p.get("paperId") or p["id"] for p in chosen]
    order = sorted(payload["nodes"], key=lambda n: n["final_rank"])
    if [n["id"] for n in order[:payload["selected_count"]]] != chosen_ids:
        raise ValueError("Replayed shortlist differs from the original search")
    linked_pairs = {tuple(sorted((edge["i"], edge["j"]))) for edge in payload["edges"]}
    if (len(linked_pairs) != audit["linked_pair_count"]
            or len({i for pair in linked_pairs for i in pair}) != audit["connected_paper_count"]):
        raise ValueError("Replayed citation links differ from the original search")
    return {**payload, "turn_id": turn_id}


def session_walk(repo: SessionRepository, session_key: str, turn_id: str | None, run_id: str | None):
    """Load only files owned by the requested session and search turn. Never repeat retrieval."""
    turns = repo.list_trace_turns(session_key)
    matches = [t for t in turns if (turn_id is None or t["turn_id"] == turn_id)
               and (run_id is None or t.get("run_id") == run_id)]
    if (turn_id is not None or run_id is not None) and not matches:
        raise SessionError("当前会话中找不到该运行回合。", 404)
    for turn in matches:
        turn_key = turn["turn_id"]
        artifacts = repo.list_artifacts(session_key, turn_key)
        if not any(a["artifact_type"].startswith("paper_search_") for a in artifacts):
            continue
        try:
            return _replay_search(repo, session_key, turn_key, artifacts)
        except (OSError, KeyError, ValueError, TypeError, AttributeError, StopIteration):
            return {"status": "unavailable", "turn_id": turn_key,
                    "reason": "该回合尚未保存完整且可核对的检索候选和排序结果。"}
    return {"status": "unavailable", "turn_id": matches[0]["turn_id"] if matches else None,
            "reason": "该回合还没有已保存的检索结果。"}


def _legacy_database(repo: SessionRepository) -> Path:
    storage = getattr(getattr(repo, "backend", None), "storage_root", "data")
    return Path(os.getenv("PAPER_RANK_STATE_DB", str(Path(storage) / "paper_rank.sqlite3")))


def delete_legacy_selections(repo: SessionRepository, session_key: str) -> None:
    """Remove pre-upgrade rows when their owner deletes a session; new installs have no such DB."""
    path = _legacy_database(repo)
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db:
            db.execute("DELETE FROM selections WHERE session=?", (session_key,))
            db.commit()


def restore_legacy_search(context: WorkflowRuntimeContext, constraints: JsonObject) -> State | None:
    """Reuse the exact candidate pool or applied order from an interrupted legacy search."""
    selection_id = constraints.get("paper_rank_selection_id")
    if not (selection_id or constraints.get("paper_rank_review") is True) or context.session_repo is None:
        return None
    path = _legacy_database(context.session_repo)
    payload = None
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            column, value = ("id", selection_id) if selection_id else ("thread", context.thread_id)
            payload = db.execute(
                f"SELECT payload FROM selections WHERE session=? AND {column}=? ORDER BY rowid DESC LIMIT 1",
                (context.session_key, value),
            ).fetchone()
    if payload is None:
        if selection_id:
            raise ValueError("原会话保存的选读清单不存在，无法恢复此次阅读。")
        return None

    item = json.loads(payload[0])
    applied = item["status"] == "applied"
    method = item["method"] if applied else "graph"
    indices = item["ranks"][method][:item["max_results"]]
    selected = [item["_raw"][i] for i in indices]
    summary = {
        **item.get("_semantic_summary", {}), "topic": item["topic"], "search_halted": False,
        "selected_paper_count": len(selected), "max_results": item["max_results"],
        "paper_rank": {"method": method, "restored_legacy_pool": True},
    }
    artifact = item.get("_artifact") if applied else None
    return State(
        search_results=selected, search_summary=summary,
        search_artifact_refs=[artifact] if artifact else [], current_step="search",
    )
