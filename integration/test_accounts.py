"""Run in the upstream working directory with the upstream Python environment."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd()))

from fastapi.testclient import TestClient
from src.api.app import create_app
from src.graph.checkpointing import build_checkpoint_bundle
from src.llm.config import CheckpointSettings
from src.repositories.sessions.sqlite import SQLiteSessionRepository
from src.repositories.settings.json import SettingsRepository
from src.services.paper_rank_accounts import COOKIE_NAME, AccountStore


ORIGIN = "https://paper-rank.test"
ADMIN_PASSWORD = "Example owner password only"
MEMBER_PASSWORD = "Example member password only"
PROVIDER_KEY = "example-api-key-for-tests-only"


class AccountTests(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "PAPER_RANK_ACCOUNTS": "1",
            "PAPER_RANK_SECURE_COOKIE": "1",
        }))
        store = AccountStore(directory / "accounts.sqlite3")
        store.create_admin("owner", ADMIN_PASSWORD)
        self.repo = SQLiteSessionRepository(storage_root=directory / "sessions")
        self.legacy = self.repo.create("Existing session").key
        settings = SettingsRepository(directory / "model.json")
        settings.save({
            "providers": {"deepseek": {
                "backend": "openai_compat", "api_base": "https://api.example.com", "api_key": PROVIDER_KEY,
            }},
            "agents": {"default_agent": {"provider": "deepseek", "model_name": "test-model"}},
        })
        with patch("src.api.app.AccountStore", return_value=store):
            self.app = create_app(
                settings_repo=settings, sessions_repo=self.repo,
                checkpoint_bundle=build_checkpoint_bundle(CheckpointSettings(backend="memory")),
            )
        self.admin = self.enterContext(self.client())
        response = self.login(self.admin, "owner", ADMIN_PASSWORD)
        self.assertEqual(response.status_code, 200, response.text)
        for attribute in ("httponly", "secure", "samesite=strict"):
            self.assertIn(attribute, response.headers["set-cookie"].lower())
        response = self.admin.post("/api/access/users", json={
            "username": "student", "password": MEMBER_PASSWORD, "role": "admin",
        })
        self.assertEqual(response.status_code, 201, response.text)
        member = response.json()["user"]
        self.assertEqual(member["role"], "member")
        self.member = self.client()
        self.addCleanup(self.member.close)
        self.assertEqual(self.login(self.member, "student", MEMBER_PASSWORD).status_code, 200)

    def client(self):
        return TestClient(self.app, base_url=ORIGIN, headers={"Origin": ORIGIN})

    @staticmethod
    def login(client, username, password):
        return client.post("/api/access/login", json={"username": username, "password": password})

    def test_legacy_and_member_sessions_are_isolated(self):
        admin_keys = [row["key"] for row in self.admin.get("/api/sessions").json()["sessions"]]
        self.assertEqual(admin_keys, [self.legacy])
        self.assertEqual(self.member.get("/api/sessions").json()["sessions"], [])
        created = self.member.post("/api/sessions", json={
            "title": "Member session", "user_id": "local-user", "workspace_scope": {"owner": "local-user"},
        })
        self.assertEqual(created.status_code, 201, created.text)
        member_key = created.json()["session"]["key"]
        uploaded = self.repo.write_artifact(
            member_key, "test", "private.txt", "private member artifact", relative_path="private.txt",
        )
        artifact = f"/artifacts/{uploaded['id']}"
        self.assertEqual(self.member.get(f"/api/sessions/{member_key}{artifact}").text, "private member artifact")
        self.assertEqual(self.admin.get(f"/api/sessions/{member_key}{artifact}").status_code, 404)
        self.assertEqual(self.admin.get(f"/api/sessions/{member_key}/webui-thread").status_code, 404)
        self.assertEqual(self.member.get(f"/api/sessions/{self.legacy}/paper-rank-walk").status_code, 404)
        self.assertEqual(self.member.get(f"/api/sessions/{self.legacy}/traces").status_code, 404)
        self.assertEqual(self.member.get(f"/api/sessions/{self.legacy}/runs/test/stream").status_code, 404)
        self.assertEqual(self.member.post(f"/api/sessions/{self.legacy}/runs/test/cancel").status_code, 404)
        self.assertEqual(self.member.delete(f"/api/sessions/{self.legacy}").status_code, 404)

    def test_admin_settings_and_guest_replay(self):
        self.assertEqual(self.member.get("/api/settings").status_code, 403)
        self.assertEqual(self.member.get("/api/settings/provider-models?provider=deepseek").status_code, 403)
        self.assertEqual(self.member.get("/api/access/users").status_code, 403)
        settings = self.admin.get("/api/settings")
        self.assertEqual(settings.status_code, 200)
        self.assertNotIn(PROVIDER_KEY, settings.text)
        self.assertIn("no-store", settings.headers["cache-control"])
        with self.client() as guest:
            self.assertEqual(guest.get("/api/access").json(), {"enabled": True, "user": None})
            self.assertEqual(guest.get("/api/settings").status_code, 401)
            self.assertEqual(guest.get("/api/sessions").status_code, 401)
            replay = guest.get("/course-evaluation/results/walk/rdma.json")
            self.assertEqual(replay.status_code, 200)
            self.assertEqual(replay.json()["selected_count"], 5)
            self.assertEqual(guest.get("/course-evaluation/results/ui/old.png").status_code, 401)

    def test_cross_origin_writes_and_revoked_session(self):
        before = self.member.cookies.get(COOKIE_NAME)
        response = self.member.post("/api/sessions", json={}, headers={"Origin": ORIGIN + ".invalid"})
        self.assertEqual(response.status_code, 403)
        response = self.member.post("/api/access/password", json={
            "current_password": MEMBER_PASSWORD, "new_password": "Replacement example member password",
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotEqual(before, self.member.cookies.get(COOKIE_NAME))
        with self.client() as stale:
            self.assertEqual(stale.get("/api/sessions", headers={"Cookie": f"{COOKIE_NAME}={before}"}).status_code, 401)
        previous = self.member.cookies.get(COOKIE_NAME)
        self.assertEqual(self.member.post("/api/access/logout").status_code, 200)
        self.assertEqual(
            self.member.get("/api/sessions", headers={"Cookie": f"{COOKIE_NAME}={previous}"}).status_code, 401,
        )


if __name__ == "__main__":
    unittest.main()
