"""Access endpoints for the optional Paper Rank accounts mode."""

from __future__ import annotations

from dataclasses import asdict
import json
import os

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from src.services.paper_rank_accounts import (
    COOKIE_NAME,
    SESSION_MAX_AGE,
    Account,
    AccountBusy,
    AccountInputError,
    AccountStore,
    InvalidCredentials,
    LoginThrottled,
    UsernameTaken,
)


async def _json_fields(request: Request, *fields: str) -> tuple[str, ...]:
    # Request validation errors must never echo a submitted password.
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "请使用 JSON 请求。")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(413, "请求内容超出限制。")
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(400, "请求内容不是有效的 JSON。") from exc
    if not isinstance(data, dict) or any(not isinstance(data.get(field), str) for field in fields):
        raise HTTPException(400, "请填写所需字段。")
    return tuple(data[field] for field in fields)


async def _call(action, *args):
    try:
        return await run_in_threadpool(action, *args)
    except AccountInputError as exc:
        raise HTTPException(400, str(exc)) from exc
    except UsernameTaken as exc:
        raise HTTPException(409, str(exc)) from exc
    except InvalidCredentials as exc:
        raise HTTPException(401, "用户名、密码或当前登录无效。") from exc
    except LoginThrottled as exc:
        raise HTTPException(429, "尝试次数过多，请稍后重试。",
                            headers={"Retry-After": str(exc.retry_after)}) from exc
    except AccountBusy as exc:
        raise HTTPException(503, "账号服务繁忙，请稍后重试。", headers={"Retry-After": "3"}) from exc


def _client_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def build_access_router(store: AccountStore | None) -> APIRouter:
    router = APIRouter(prefix="/api/access", tags=["access"])
    secure_cookie = os.getenv("PAPER_RANK_SECURE_COOKIE") == "1"

    def access_response(account: Account | None, token: str | None = None) -> JSONResponse:
        response = JSONResponse(
            {"enabled": store is not None, "user": asdict(account) if account else None},
            headers={"Cache-Control": "no-store"},
        )
        if token is not None:
            response.set_cookie(COOKIE_NAME, token, max_age=SESSION_MAX_AGE, path="/",
                                httponly=True, secure=secure_cookie, samesite="strict")
        return response

    def require_store() -> AccountStore:
        if store is None:
            raise HTTPException(404, "账号模式未启用。")
        return store

    async def require_admin(request: Request) -> AccountStore:
        accounts = require_store()
        account = await _call(accounts.authenticate, request.cookies.get(COOKIE_NAME))
        if not account:
            raise HTTPException(401, "请先登录。")
        if account.role != "admin":
            raise HTTPException(403, "此操作需要管理员权限。")
        return accounts

    @router.get("")
    async def status(request: Request):
        account = await _call(store.authenticate, request.cookies.get(COOKIE_NAME)) if store else None
        return access_response(account)

    @router.post("/login")
    async def login(request: Request):
        accounts = require_store()
        username, password = await _json_fields(request, "username", "password")
        account, token = await _call(accounts.login, username, password, _client_address(request))
        return access_response(account, token)

    @router.post("/logout")
    async def logout(request: Request):
        accounts = require_store()
        if request.headers.get("sec-fetch-site") in {"same-site", "cross-site"}:
            raise HTTPException(403, "请在站内退出登录。")
        await _call(accounts.logout, request.cookies.get(COOKIE_NAME))
        response = access_response(None)
        response.delete_cookie(COOKIE_NAME, path="/", httponly=True, secure=secure_cookie, samesite="strict")
        return response

    @router.post("/password")
    async def change_password(request: Request):
        accounts = require_store()
        current, new = await _json_fields(request, "current_password", "new_password")
        account, token = await _call(
            accounts.change_password, request.cookies.get(COOKIE_NAME), current, new, _client_address(request)
        )
        return access_response(account, token)

    @router.get("/users")
    async def list_users(request: Request):
        accounts = await require_admin(request)
        users = await _call(accounts.list_users)
        return JSONResponse({"users": [asdict(user) for user in users]}, headers={"Cache-Control": "no-store"})

    @router.post("/users", status_code=201)
    async def create_user(request: Request):
        accounts = await require_admin(request)
        username, password = await _json_fields(request, "username", "password")
        user = await _call(accounts.create_member, username, password)
        return JSONResponse({"user": asdict(user)}, status_code=201, headers={"Cache-Control": "no-store"})

    return router
