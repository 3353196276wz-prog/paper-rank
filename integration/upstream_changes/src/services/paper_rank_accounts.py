"""Local accounts and opaque sessions for an optional shared Paper Rank installation."""

from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from dataclasses import dataclass
from getpass import GetPassWarning, getpass
import hashlib
import os
from pathlib import Path
import re
import secrets
import sqlite3
from threading import BoundedSemaphore
from time import time
from uuid import uuid4
import warnings


DEFAULT_ACCOUNT_DB = Path("data/paper_rank_accounts.sqlite3")
COOKIE_NAME = "paper_rank_session"
SESSION_MAX_AGE = 24 * 60 * 60
_ATTEMPT_WINDOW = 15 * 60
_USERNAME = re.compile(r"[a-z0-9][a-z0-9_.-]{2,31}", re.ASCII)
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}", re.ASCII)
_HASH_SLOTS = BoundedSemaphore(2)


@dataclass(frozen=True, slots=True)
class Account:
    id: str
    username: str
    role: str


class AccountInputError(ValueError):
    pass


class UsernameTaken(ValueError):
    pass


class InvalidCredentials(ValueError):
    pass


class LoginThrottled(Exception):
    def __init__(self, retry_after: int):
        self.retry_after = retry_after


class AccountBusy(Exception):
    pass


def _username(value: str) -> str:
    name = value.strip()
    if not name.isascii() or not _USERNAME.fullmatch(name.lower()):
        raise AccountInputError("用户名须为 3–32 个字符，以英文字母或数字开头，可使用点、下划线和连字符。")
    return name.lower()


def _password(value: str, *, new: bool) -> bytes:
    minimum = 12 if new else 1
    if not minimum <= len(value) <= 256:
        raise AccountInputError(f"密码须为 {minimum}–256 个字符。")
    try:
        return value.encode("utf-8")
    except UnicodeError as exc:
        raise AccountInputError("密码包含无效字符。") from exc


def _password_hash(password: bytes, salt: bytes) -> bytes:
    if not _HASH_SLOTS.acquire(blocking=False):
        raise AccountBusy()
    try:
        return hashlib.scrypt(password, salt=salt, n=2**15, r=8, p=3, maxmem=64 * 1024**2, dklen=32)
    finally:
        _HASH_SLOTS.release()


def _token_hash(token: str | None) -> bytes | None:
    if token is None or not _TOKEN.fullmatch(token):
        return None
    return hashlib.sha256(token.encode("ascii")).digest()


def _public_account(row: sqlite3.Row) -> Account:
    return Account(row["id"], row["username"], row["role"])


class AccountStore:
    """Accounts live in a separate database from the existing workflow and session state."""

    def __init__(self, path: Path | str = DEFAULT_ACCOUNT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'member')),
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS account_sessions (
                    token_hash BLOB PRIMARY KEY,
                    account_id TEXT NOT NULL REFERENCES accounts (id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS account_sessions_by_account ON account_sessions (account_id);
                CREATE INDEX IF NOT EXISTS account_sessions_by_expiry ON account_sessions (expires_at);
                CREATE TABLE IF NOT EXISTS account_attempts (
                    subject TEXT PRIMARY KEY,
                    count INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS account_attempts_by_expiry ON account_attempts (expires_at);
            """)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db

    @staticmethod
    def _account_for_token(db: sqlite3.Connection, digest: bytes) -> sqlite3.Row | None:
        return db.execute("""
            SELECT a.id, a.username, a.role, a.salt, a.password_hash
            FROM account_sessions AS s JOIN accounts AS a ON a.id = s.account_id
            WHERE s.token_hash = ? AND s.expires_at > ?
        """, (digest, int(time()))).fetchone()

    @staticmethod
    def _issue_token(db: sqlite3.Connection, account_id: str) -> str:
        now = int(time())
        token = secrets.token_urlsafe(32)
        db.execute("DELETE FROM account_sessions WHERE expires_at <= ?", (now,))
        db.execute("INSERT INTO account_sessions VALUES (?, ?, ?)",
                   (_token_hash(token), account_id, now + SESSION_MAX_AGE))
        return token

    def authenticate(self, token: str | None) -> Account | None:
        digest = _token_hash(token)
        if digest is None:
            return None
        with self._connect() as db:
            row = self._account_for_token(db, digest)
        return _public_account(row) if row else None

    def _create(self, username: str, password: str, role: str) -> Account:
        name = _username(username)
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(_password(password, new=True), salt)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM accounts WHERE username = ?", (name,)).fetchone():
                raise UsernameTaken("该用户名已存在。")
            is_first_admin = role == "admin" and not db.execute(
                "SELECT 1 FROM accounts WHERE role = 'admin' LIMIT 1"
            ).fetchone()
            account = Account("local-user" if is_first_admin else str(uuid4()), name, role)
            db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?, ?)",
                       (account.id, account.username, account.role, salt, password_hash))
        return account

    def create_admin(self, username: str, password: str) -> Account:
        return self._create(username, password, "admin")

    def create_member(self, username: str, password: str) -> Account:
        return self._create(username, password, "member")

    def list_users(self) -> list[Account]:
        with self._connect() as db:
            return [_public_account(row) for row in db.execute(
                "SELECT id, username, role FROM accounts ORDER BY username"
            )]

    def _take_attempt(self, client: str, subject: str) -> None:
        now = int(time())
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM account_attempts WHERE expires_at <= ?", (now,))
            limits = [(f"ip:{client}", 30), (subject, 8)]
            for key, limit in limits:
                row = db.execute(
                    "SELECT count, expires_at FROM account_attempts WHERE subject = ?", (key,)
                ).fetchone()
                if row and row["count"] >= limit:
                    raise LoginThrottled(max(1, row["expires_at"] - now))
            db.executemany("""
                INSERT INTO account_attempts VALUES (?, 1, ?)
                ON CONFLICT (subject) DO UPDATE SET count = count + 1
            """, [(key, now + _ATTEMPT_WINDOW) for key, _ in limits])

    def login(self, username: str, password: str, client: str) -> tuple[Account, str]:
        try:
            name = _username(username)
            secret = _password(password, new=False)
        except AccountInputError as exc:
            raise InvalidCredentials() from exc
        subject = f"login:{name}"
        self._take_attempt(client, subject)
        with self._connect() as db:
            row = db.execute("SELECT * FROM accounts WHERE username = ?", (name,)).fetchone()
        candidate_hash = _password_hash(secret, row["salt"] if row else bytes(16))
        expected = row["password_hash"] if row else bytes(32)
        if not secrets.compare_digest(candidate_hash, expected) or row is None:
            raise InvalidCredentials()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT * FROM accounts WHERE id = ?", (row["id"],)).fetchone()
            if current is None or not secrets.compare_digest(current["password_hash"], expected):
                raise InvalidCredentials()
            db.execute("DELETE FROM account_attempts WHERE subject = ?", (subject,))
            return _public_account(current), self._issue_token(db, current["id"])

    def logout(self, token: str | None) -> None:
        digest = _token_hash(token)
        if digest is not None:
            with self._connect() as db:
                db.execute("DELETE FROM account_sessions WHERE token_hash = ?", (digest,))

    def change_password(
        self, token: str | None, current_password: str, new_password: str, client: str
    ) -> tuple[Account, str]:
        digest = _token_hash(token)
        if digest is None:
            raise InvalidCredentials()
        with self._connect() as db:
            row = self._account_for_token(db, digest)
        if row is None:
            raise InvalidCredentials()
        subject = f"password:{row['id']}"
        self._take_attempt(client, subject)
        previous = _password(current_password, new=False)
        replacement = _password(new_password, new=True)
        if not secrets.compare_digest(_password_hash(previous, row["salt"]), row["password_hash"]):
            raise InvalidCredentials()
        if secrets.compare_digest(previous, replacement):
            raise AccountInputError("请使用不同于当前密码的新密码。")
        salt = secrets.token_bytes(16)
        password_hash = _password_hash(replacement, salt)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            active = self._account_for_token(db, digest)
            if active is None or not secrets.compare_digest(active["password_hash"], row["password_hash"]):
                raise InvalidCredentials()
            db.execute("UPDATE accounts SET salt = ?, password_hash = ? WHERE id = ?",
                       (salt, password_hash, row["id"]))
            db.execute("DELETE FROM account_sessions WHERE account_id = ?", (row["id"],))
            db.execute("DELETE FROM account_attempts WHERE subject = ?", (subject,))
            return _public_account(row), self._issue_token(db, row["id"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="action", required=True).add_parser("create-admin")
    command.add_argument("username")
    command.add_argument("--database", type=Path, default=DEFAULT_ACCOUNT_DB)
    args = parser.parse_args()
    try:
        if not os.isatty(0):
            raise AccountInputError("请在交互式终端运行，以便隐藏输入的密码。")
        with warnings.catch_warnings():
            warnings.simplefilter("error", GetPassWarning)
            password = getpass("管理员密码：")
            confirmation = getpass("确认密码：")
        if password != confirmation:
            raise AccountInputError("两次输入的密码不同。")
        admin = AccountStore(args.database).create_admin(args.username, password)
    except (AccountInputError, UsernameTaken) as exc:
        parser.exit(2, f"{exc}\n")
    except GetPassWarning:
        parser.exit(2, "当前终端无法隐藏密码输入。\n")
    except (EOFError, KeyboardInterrupt):
        parser.exit(2, "未创建管理员。\n")
    print(f"已创建管理员 {admin.username}（{admin.id}）。")


if __name__ == "__main__":
    main()
