from __future__ import annotations

import asyncio
import os
import re
import sys
import time
import uuid
from contextlib import asynccontextmanager
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from api.router import router
from src.research_intelligence_system.config.settings import (
    settings,
    validate_startup_security,
)
from src.research_intelligence_system.database.database import init_db
from src.research_intelligence_system.services.redis_service import get_redis
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import (
    chat_id_var,
    paper_id_var,
    request_id_var,
    user_id_var,
)

logger = get_logger(__name__)
_LOOP = "uvloop" if sys.platform != "win32" else "asyncio"


_SESSION_PATH_RE = re.compile(r"(/auth/session/)[^/]+")


@asynccontextmanager
async def lifespan(app: FastAPI):
    validate_startup_security(settings)
    logger.info("Starting up …")
    await init_db()
    await get_redis()
    # API stays lightweight by default so the separate worker holds GPU models once.
    if (
        os.getenv("AMARIS_API_PREWARM_EMBEDDINGS") == "1"
        and os.getenv("AMARIS_DISABLE_PREWARM") != "1"
    ):
        from src.research_intelligence_system.rag.vector_store import _store

        asyncio.get_running_loop().run_in_executor(None, lambda: _store.embeddings)
    logger.info("Ready.")
    yield
    logger.info("Shutting down.")


def create_app() -> FastAPI:
    if settings.is_production:
        validate_startup_security(settings)

    app = FastAPI(
        title="Research Intelligence API",
        version="3.0.0",
        lifespan=lifespan,
        docs_url=None if settings.is_production else "/docs",
        redoc_url=None if settings.is_production else "/redoc",
        openapi_url=None if settings.is_production else "/openapi.json",
    )

    # ── Middleware ────────────────────────────────────────────────────────────
    app.add_middleware(GZipMiddleware, minimum_size=1000)  # compress responses > 1KB

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.FRONTEND_ORIGIN_URL],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request ID + timing ───────────────────────────────────────────────────
    @app.middleware("http")
    async def _timing(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        t_req = request_id_var.set(req_id)
        t_usr = user_id_var.set(None)
        t_chat = chat_id_var.set(None)
        t_paper = paper_id_var.set(None)
        t0 = time.perf_counter()
        try:
            res = await call_next(request)
        finally:
            request_id_var.reset(t_req)
            user_id_var.reset(t_usr)
            chat_id_var.reset(t_chat)
            paper_id_var.reset(t_paper)
        ms = round((time.perf_counter() - t0) * 1000)
        res.headers["X-Request-ID"] = req_id
        res.headers["X-Response-Time-Ms"] = str(ms)
        res.headers.setdefault("X-Content-Type-Options", "nosniff")
        res.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        res.headers.setdefault("X-Frame-Options", "DENY")
        safe_path = _SESSION_PATH_RE.sub(r"\1[redacted]", request.url.path)
        # Rebind briefly so the access log line carries the same request_id
        t_log = request_id_var.set(req_id)
        try:
            logger.info(f"{request.method} {safe_path} -> {res.status_code} ({ms}ms)")
        finally:
            request_id_var.reset(t_log)
        return res

    # ── Global error handler ──────────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def _err(request: Request, exc: Exception):
        safe_path = _SESSION_PATH_RE.sub(r"\1[redacted]", request.url.path)
        logger.exception(f"Unhandled: {safe_path}")
        detail = "Internal server error." if settings.is_production else str(exc)
        return JSONResponse(status_code=500, content={"detail": detail})

    app.include_router(router)
    return app


app = create_app()

if __name__ == "__main__":
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
        loop=_LOOP,
        http="httptools",
    )
