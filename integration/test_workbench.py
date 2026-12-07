"""Exercise automatic ranking through the native search node, its artifacts and session APIs.

Run with the pinned upstream environment and checkout as the current directory.
The model and external retrieval boundary are replaced with deterministic responses.
"""
import asyncio
from collections import Counter
from contextlib import ExitStack, closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path.cwd()))
from fastapi.testclient import TestClient
from src.agents.searchAgent import SearchIntent, SearchSubtopic
from src.api.app import create_app
from src.graph.checkpointing import build_checkpoint_bundle
from src.graph.runtime import WorkflowRuntimeContext
from src.graph.search_node import run_search_agent_node
from src.llm.config import CheckpointSettings
from src.paper_retrieval.models import PaperDocument, SearchResponse
from src.repositories.sessions.sqlite import SQLiteSessionRepository
from src.services.paper_rank import rank_search_candidates, session_walk
from src.services.sessions import SessionError

ROOT = Path(__file__).resolve().parents[1]


def corpus():
    return [
        PaperDocument(
            id=f"W{i}", title="Shared title", abstract="citation recommendation", source="openalex",
            metadata={"openalex_id": f"W{i}", "referenced_works": [] if i == 4 else ["W4"]},
        )
        for i in range(1, 6)
    ]


class SearchTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = SQLiteSessionRepository(storage_root=self.folder)
        self.key = self.repo.create().key
        self.context = WorkflowRuntimeContext(
            session_key=self.key, turn_id="turn-a", thread_id=f"{self.key}:turn-a", session_repo=self.repo
        )
        self.docs = corpus()
        self.topic = "citation recommendation"
        self.constraints = {"sources": ["openalex"], "max_results": 2, "year_from": 2019, "year_to": 2025}
        self.intent = SearchIntent(
            topic=self.topic, keywords=["citation"], sources=["openalex"], max_results=2,
            subtopics=[SearchSubtopic(self.topic, "citation")], year_from=2019, year_to=2025,
            excluded_terms=["patent"],
        )
        stubs = self.enterContext(ExitStack())
        self.reporter = stubs.enter_context(patch("src.graph.search_node._resolve_reporter")).return_value
        stubs.enter_context(patch("src.graph.search_node.load_search_agent_llm", return_value=None))
        self.plan = stubs.enter_context(patch(
            "src.graph.search_node.SearchAgent.async_run", new=AsyncMock(return_value={"search_intent": self.intent})
        ))
        self.fetch = stubs.enter_context(patch(
            "src.graph.search_node.PaperSearchService.async_search",
            new=AsyncMock(return_value=SearchResponse("", ["openalex"], {"openalex": 5}, papers=self.docs)),
        ))
        self.filter = stubs.enter_context(patch(
            "src.graph.search_node._filter_semantically_relevant",
            new=AsyncMock(return_value=(self.docs[1:], [{"paper_id": "W1"}])),
        ))

    async def search(self):
        state = {"request": {"topic": self.topic, "constraints": self.constraints}}
        return await asyncio.wait_for(run_search_agent_node()(state, SimpleNamespace(context=self.context)), 8)

    def rank_progress(self):
        messages = [c.args[0] for c in self.reporter.progress.call_args_list
                    if c.kwargs.get("stage") == "rank_completed"]
        self.assertEqual(len(messages), 1)
        return messages[0]

    async def test_walk_uses_committed_candidates_and_respects_session_and_turn(self):
        await self.search()
        self.repo.append_event(self.key, "node_end", metadata={"turn_id": "turn-a", "run_id": "run-a"})
        payload = session_walk(self.repo, self.key, None, "run-a")
        self.assertEqual(payload["turn_id"], "turn-a")
        self.assertEqual(payload["status"], "ready")
        self.assertEqual([n["id"] for n in payload["nodes"]], ["W2", "W3", "W4", "W5"])
        self.assertEqual([n["final_rank"] for n in payload["nodes"]], [2, 3, 1, 4])
        self.assertEqual(len(payload["edges"]), 3)
        self.assertEqual(payload, session_walk(self.repo, self.key, None, None))
        other = self.repo.create().key
        with self.assertRaises(SessionError):
            session_walk(self.repo, other, None, "run-a")
        self.repo.append_event(self.key, "node_end", metadata={"turn_id": "turn-b", "run_id": "run-b"})
        with self.assertRaises(SessionError):
            session_walk(self.repo, self.key, "turn-b", "run-a")
        self.assertEqual(session_walk(self.repo, self.key, "turn-b", None)["status"], "unavailable")
        manifest_path = next(self.folder.rglob("search_manifest.json"))
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        manifest["summary"]["paper_rank"]["candidate_ids"].append("absent-paper")
        manifest_path.write_text(json.dumps(manifest), encoding="utf8")
        self.assertEqual(session_walk(self.repo, self.key, "turn-a", None)["status"], "unavailable")
        self.fetch.assert_awaited_once()

    async def test_native_search_ranks_once_after_filter_before_limit_and_persists_order(self):
        state = await self.search()
        self.fetch.assert_awaited_once()
        request = self.fetch.await_args.kwargs
        self.assertEqual((request["source"], request["year_from"], request["year_to"], request["excluded_terms"]),
                         ("openalex", 2019, 2025, ["patent"]))
        self.assertFalse(request["truncate"])
        self.filter.assert_awaited_once()
        self.assertEqual([p["paperId"] for p in state["search_results"]], ["W4", "W2"])
        details = state["search_summary"]["paper_rank"]
        self.assertEqual(details, {
            "method": "graph", "candidate_ids": ["W2", "W3", "W4", "W5"],
            "connected_paper_count": 4, "linked_pair_count": 3,
        })
        self.assertEqual(state["search_summary"]["semantic_discarded_count"], 1)
        self.assertEqual(self.rank_progress(), "语义筛选保留 4 篇，按文本与引文关系排序后选出 2 篇进入阅读")
        artifact_file = next(self.folder.rglob("search_ranked_results.json"))
        artifact = json.loads(artifact_file.read_text(encoding="utf8"))
        self.assertEqual(artifact["selected_papers"], state["search_results"])
        manifest = json.loads(next(self.folder.rglob("search_manifest.json")).read_text(encoding="utf8"))
        self.assertEqual(manifest["summary"]["paper_rank"], details)
        self.assertFalse(list(self.folder.rglob("paper_rank.sqlite3")))
        self.assertNotIn("reading_list", Counter(a["artifact_type"] for a in state["search_artifact_refs"]))

    async def test_no_edges_falls_back_to_source_text_fusion(self):
        for i, paper in enumerate(self.docs):
            paper.abstract = "citation recommendation" if i == 3 else "ecology"
            paper.metadata = {}
        state = await self.search()
        self.assertEqual(state["search_summary"]["paper_rank"]["method"], "fusion")
        self.assertEqual(session_walk(self.repo, self.key, "turn-a", None)["edges"], [])
        self.assertIn("按来源与文本融合排序后选出 2 篇", self.rank_progress())
        self.assertEqual([p["paperId"] for p in state["search_results"]], ["W2", "W4"])

    async def test_no_surviving_papers_stays_empty(self):
        self.filter.return_value = ([], [{"paper_id": p.id} for p in self.docs])
        state = await self.search()
        self.assertEqual(state["search_results"], [])
        self.assertEqual(state["search_summary"]["paper_rank"]["method"], "empty")
        self.assertEqual(session_walk(self.repo, self.key, "turn-a", None)["status"], "empty")
        self.assertIn("没有可进入阅读的候选论文", self.rank_progress())

    async def test_no_research_for_saved_legacy_pool_or_explicit_old_selection(self):
        path = self.folder / "paper_rank.sqlite3"
        self.context.turn_id = "resumed-turn"
        rows = [p.to_dict() for p in self.docs]
        legacy = {
            "id": "sel", "topic": self.topic, "status": "pending", "_raw": rows, "max_results": 2,
            "ranks": {"graph": [3, 1, 2, 0, 4], "source": [0, 1, 2, 3, 4]},
        }
        with closing(sqlite3.connect(path)) as db:
            db.execute("CREATE TABLE selections (id TEXT PRIMARY KEY, session TEXT, thread TEXT, payload TEXT)")
            db.execute("INSERT INTO selections VALUES (?,?,?,?)",
                       ("sel", self.key, self.context.thread_id, json.dumps(legacy)))
            db.commit()
            self.constraints["paper_rank_review"] = True
            pending = await self.search()
            self.assertEqual(pending["search_results"], [rows[3], rows[1]])
            legacy.update(status="applied", method="source", _artifact={"id": "original-artifact"})
            db.execute("UPDATE selections SET payload=?", (json.dumps(legacy),))
            db.commit()
            self.constraints = {"paper_rank_selection_id": "sel"}
            applied = await self.search()
            self.assertEqual(applied["search_results"], rows[:2])
            self.assertEqual(applied["search_artifact_refs"], [legacy["_artifact"]])
            self.context.session_key = self.repo.create().key
            with self.assertRaises(ValueError):
                await self.search()
        self.fetch.assert_not_awaited()
        self.plan.assert_not_awaited()


class WorkbenchTest(unittest.TestCase):
    def test_legacy_walk_bookmarks_redirect_to_native_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = SQLiteSessionRepository(storage_root=folder)
            app = create_app(sessions_repo=repo, checkpoint_bundle=build_checkpoint_bundle(CheckpointSettings(backend="memory")))
            with TestClient(app, follow_redirects=False) as client:
                for path in ("/course-evaluation/walk", "/course-evaluation/walk/", "/course-evaluation/walk/index.html"):
                    response = client.get(path, params={"embed": 1, "data": "https://example.com/", "unused": "drop"})
                    self.assertEqual(response.status_code, 307)
                    self.assertEqual(response.headers["location"], "/sessions?walk=fewrel")
                paper = "10.1234/a+b & 示例"
                old = {"session": "sample-session", "turn_id": "original-turn", "run": "ignored",
                       "paper": paper, "embed": "1", "next": "//example.com"}
                response = client.get("/course-evaluation/walk/", params=old)
                dest = urlsplit(response.headers["location"])
                self.assertEqual((dest.netloc, dest.path), ("", "/sessions"))
                self.assertEqual(parse_qs(dest.query), {"session": ["sample-session"], "turn": ["original-turn"],
                                                       "walk": ["1"], "paper": [paper]})
                run = client.get("/course-evaluation/walk", params={"session": "s", "run_id": "r"})
                self.assertEqual(parse_qs(urlsplit(run.headers["location"]).query),
                                 {"session": ["s"], "run": ["r"], "walk": ["1"]})
                graph = client.get("/course-evaluation/results/walk/fewrel.json")
                self.assertEqual(graph.status_code, 200)
                self.assertEqual(len(graph.json()["nodes"]), 107)

    def test_original_api_and_separate_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = SQLiteSessionRepository(storage_root=folder)
            app = create_app(sessions_repo=repo, checkpoint_bundle=build_checkpoint_bundle(CheckpointSettings(backend="memory")))
            with TestClient(app) as client:
                walk_route = "/api/sessions/{session_key}/paper-rank-walk"
                rank_routes = {path: route for path, route in app.openapi()["paths"].items() if "paper-rank" in path}
                self.assertEqual(set(rank_routes), {walk_route})
                self.assertEqual(set(rank_routes[walk_route]), {"get"})
                response = client.post("/api/sessions", json={"title": "检索测试"})
                self.assertIn(response.status_code, (200, 201))
                key = response.json()["session"]["key"]
                walk_path = f"/api/sessions/{key}/paper-rank-walk"
                self.assertEqual(client.get(walk_path).json()["status"], "unavailable")
                self.assertEqual(client.get(walk_path, params={"turn_id": "other-turn"}).status_code, 404)
                self.assertEqual(client.get("/api/sessions/missing/paper-rank-walk").status_code, 404)
                self.assertEqual(client.get(f"/api/sessions/{key}/webui-thread").status_code, 200)
                replay = client.get("/course-evaluation/results/walk/rdma.json")
                self.assertEqual(replay.status_code, 200)
                self.assertEqual(replay.json()["selected_count"], 5)

                catalog = client.get("/course-evaluation/results/catalog.json")
                if (ROOT / "results/catalog.json").is_file():
                    self.assertEqual(catalog.status_code, 200)
                    page = client.get("/course-evaluation/?q=53080736_method")
                    self.assertEqual(page.status_code, 200)
                    self.assertIn('href="/sessions?walk=fewrel"', page.text)
                else:
                    self.assertEqual(catalog.status_code, 404)
                self.assertEqual(client.delete(f"/api/sessions/{key}").status_code, 200)
                self.assertFalse((Path(folder) / "paper_rank.sqlite3").exists())

    def test_isolated_paper_and_malformed_reference_values_remain_readable(self):
        docs = corpus()[:1]
        docs[0].metadata = {"openalex_id": 123, "referenced_works": [None, {"id": "W2"}]}
        selected, summary = rank_search_candidates("citation", docs, 5)
        self.assertEqual(selected, docs)
        self.assertEqual(summary["method"], "fusion")


if __name__ == "__main__":
    unittest.main(verbosity=2)
