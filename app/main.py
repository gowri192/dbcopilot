import logging
import math
import threading
import uuid
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .audit import AuditLog
from .config import Settings, load_settings
from .security import ApiKeys, RateLimiter
from .service import AskService, build_service

logger = logging.getLogger("dbcopilot")

STATIC_DIR = Path(__file__).resolve().parent / "static"
# The page may load only its own files: no inline scripts or styles, no other sites, no framing.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: Literal["rag", "full"] = "rag"


class PreviewRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: dict | None = None):
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


def create_app(settings: Settings | None = None, service: AskService | None = None, *,
               limiter: RateLimiter | None = None, audit: AuditLog | None = None) -> FastAPI:
    """App factory. Tests pass fake settings, a fake service, a limiter with a fake clock; production builds
    the real service lazily, so /api/health works even before the database is reachable."""
    settings = settings or load_settings()
    keys = ApiKeys(settings.api_keys)
    limiter = limiter or RateLimiter(settings.rate_limit_per_minute)
    audit = audit or AuditLog(settings.audit_log_path, settings.audit_log_questions)
    if not keys.enabled:
        logger.warning("API_KEYS is not set: the API is open. Keep it on 127.0.0.1.")

    app = FastAPI(title="DB Copilot")
    app.state.settings = settings
    app.state.service = service
    build_lock = threading.Lock()

    def get_service() -> AskService:
        with build_lock:
            if app.state.service is None:
                app.state.service = build_service(settings)
            return app.state.service

    def guard(cost: int):
        """Runs before the route: API key first (401), then the rate limit (429)."""
        def dependency(request: Request, x_api_key: str | None = Header(default=None)) -> None:
            label = "open"
            who = request.client.host if request.client else "unknown"
            if keys.enabled:
                label = keys.check(x_api_key)
                if label is None:
                    raise ApiError(401, "UNAUTHORIZED", "A valid API key is required.")
                who = label
            wait = limiter.check(who, cost)
            if wait > 0:
                raise ApiError(429, "RATE_LIMITED", "Too many requests. Try again shortly.",
                               {"Retry-After": str(math.ceil(wait))})
            request.state.client = label
            request.state.request_id = uuid.uuid4().hex[:12]
        return dependency

    @app.exception_handler(ApiError)
    async def api_error(_request: Request, exc: ApiError):
        return JSONResponse({"status": "error", "error": {"code": exc.code, "message": exc.message}},
                            status_code=exc.status, headers=exc.headers)

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception):
        logger.exception("unhandled error")
        return JSONResponse({"status": "error", "error": {"code": "INTERNAL", "message": "Something went wrong."}},
                            status_code=500)

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")      # answers contain data: never cache them
        return response

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "max_rows": settings.max_rows, "query_timeout_ms": settings.query_timeout_ms,
                "schema_top_k": settings.schema_top_k}

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request, _: None = Depends(guard(1))):
        result = get_service().ask(body.question, body.mode)
        audit.record(request.state.request_id, request.state.client, body.question, result)
        return JSONResponse(result.to_dict(), status_code=result.http_status,
                            headers={"X-Request-ID": request.state.request_id})

    @app.post("/api/compare")
    def compare(body: PreviewRequest, request: Request, _: None = Depends(guard(2))):
        """Both pipelines for one question, run at the same time. A failure in one never hides the other."""
        both = get_service().compare(body.question)
        for result in (both["rag"], both["full"]):
            audit.record(request.state.request_id, request.state.client, body.question, result)
        payload = {"rag": both["rag"].to_dict(), "full": both["full"].to_dict(), "comparison": both["comparison"]}
        return JSONResponse(payload, headers={"X-Request-ID": request.state.request_id})

    @app.get("/api/schema")
    def schema(_: None = Depends(guard(1))):
        return get_service().schema()

    @app.post("/api/schema/refresh")
    def refresh(_: None = Depends(guard(1))):
        return get_service().schema(force=True)

    @app.post("/api/schema/select")
    def select(body: PreviewRequest, _: None = Depends(guard(1))):
        return get_service().preview(body.question)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app