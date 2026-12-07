"""Enforce account access at the workspace API boundary."""
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.services.paper_rank_accounts import COOKIE_NAME, AccountStore


SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
PUBLIC_API = frozenset({
    ("GET", "/api/access"),
    ("POST", "/api/access/login"),
})
PUBLIC_REPLAYS = frozenset({
    "/course-evaluation/results/walk/rdma.json",
    "/course-evaluation/results/walk/fewrel.json",
    "/course-evaluation/walk",
    "/course-evaluation/walk/",
    "/course-evaluation/walk/index.html",
})


def api_error(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "status": status}},
        headers={"Cache-Control": "no-store"},
    )


class AccountAccessMiddleware:
    def __init__(self, app: ASGIApp, store: AccountStore):
        self.app = app
        self.store = store

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope["path"]
        api = path == "/api" or path.startswith("/api/")
        private_course_file = (
            (path == "/course-evaluation" or path.startswith("/course-evaluation/"))
            and path not in PUBLIC_REPLAYS
        )
        if not api and not private_course_file:
            await self.app(scope, receive, send)
            return

        request = Request(scope)
        if request.method not in SAFE_METHODS:
            expected_origin = f"{request.url.scheme}://{request.url.netloc}"
            if request.headers.get("origin") != expected_origin:
                await api_error(403, "请从工作台的同一地址提交操作。")(scope, receive, send)
                return

        token = request.cookies.get(COOKIE_NAME)
        account = await run_in_threadpool(self.store.authenticate, token) if token else None
        request.state.paper_rank_account = account
        if account is None and (request.method, path) not in PUBLIC_API:
            await api_error(401, "请先登录。")(scope, receive, send)
            return
        admin_only = private_course_file or path == "/api/settings" or path.startswith("/api/settings/")
        if admin_only and (account is None or account.role != "admin"):
            await api_error(403, "此页面或操作仅向管理员开放。")(scope, receive, send)
            return

        async def prevent_cache(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, prevent_cache)
