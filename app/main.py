import hmac
import time
import uuid
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.llm import LLMRouter, LLMTimeoutError, LLMUpstreamError, RateLimitedError, partition_items
from app.preprocess import normalize_text
from app.rag import CorpusRetriever
from app.risk import predict_item_risk
from app.schemas import ChatRequest, ChatResponse, ExtractRequest, ExtractResponse, PredictRiskRequest, PredictRiskResponse


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: list[dict] | None = None):
        self.status_code, self.code, self.message, self.details = status_code, code, message, details


def verify_internal_key(
    x_internal_key: str | None = Header(default=None, alias="X-Internal-Key"),
    settings: Settings = Depends(get_settings),
) -> str:
    if not x_internal_key or not hmac.compare_digest(x_internal_key, settings.internal_api_key):
        raise APIError(401, "UNAUTHORIZED", "Kunci internal tidak ada atau tidak valid.")
    return x_internal_key


def _error_json(status_code: int, code: str, message: str, request: Request, details: list[dict] | None = None) -> JSONResponse:
    req_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    body: dict = {"error": {"code": code, "message": message, "request_id": req_id}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=body)


def create_app(llm_router: LLMRouter | None = None, retriever: CorpusRetriever | None = None) -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="GO Saudagar AI & ML Service", version="1.0.0")
    router_llm = llm_router or LLMRouter.from_settings(settings)
    rag = retriever or CorpusRetriever.from_default_corpus()

    @app.exception_handler(APIError)
    async def on_api_error(request: Request, exc: APIError) -> JSONResponse:
        return _error_json(exc.status_code, exc.code, exc.message, request, exc.details)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"field": ".".join(str(x) for x in e["loc"] if x != "body"), "message": e["msg"]} for e in exc.errors()]
        return _error_json(422, "VALIDATION_ERROR", "Data tidak valid.", request, details)

    @app.exception_handler(RateLimitedError)
    async def on_rate_limit(request: Request, _: RateLimitedError) -> JSONResponse:
        return _error_json(429, "RATE_LIMITED", "Kuota layanan LLM sedang penuh. Coba lagi sebentar.", request)

    @app.exception_handler(LLMTimeoutError)
    async def on_timeout(request: Request, _: LLMTimeoutError) -> JSONResponse:
        return _error_json(504, "LLM_TIMEOUT", "Layanan AI melewati batas waktu.", request)

    @app.exception_handler(LLMUpstreamError)
    async def on_upstream(request: Request, _: LLMUpstreamError) -> JSONResponse:
        return _error_json(502, "LLM_UPSTREAM_ERROR", "Penyedia LLM mengalami gangguan.", request)

    @app.get("/health", tags=["Health"])
    def health(cfg: Settings = Depends(get_settings)) -> dict:
        llm_ok = "ok" if (cfg.ninerouter_api_key or cfg.gemini_api_key or cfg.groq_api_key) else "degraded"
        return {"status": "ok", "llm": llm_ok, "ml_model": "ok", "model_version": cfg.ml_model_version}

    @app.post("/chat", response_model=ChatResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def chat(payload: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        msg = normalize_text(payload.message)
        history = [{"role": m.role, "content": normalize_text(m.content)} for m in payload.history]
        pending = [p.model_dump() for p in payload.pending_items]
        rag_ctx = [f"[{c.source}]\n{c.content}" for c in rag.retrieve(msg, top_k=3)]

        out = router_llm.generate(msg, history, pending, rag_ctx)
        extracted, partial, missing = partition_items(out.items)
        if out.intent == "out_of_context":
            extracted, partial, missing = [], [], []

        return ChatResponse(
            reply=out.reply,
            intent=out.intent,
            extracted_items=extracted,
            missing_fields=missing,
            partial_items=partial or None,
            escalate=out.escalate,
            escalation_reason=out.escalation_reason,
            model=out.model,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    @app.post("/extract", response_model=ExtractResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def extract(payload: ExtractRequest) -> ExtractResponse:
        out = router_llm.generate(normalize_text(payload.message), [], [], [])
        extracted, _, missing = partition_items(out.items)
        return ExtractResponse(extracted_items=extracted, missing_fields=missing)

    @app.post("/predict-risk", response_model=PredictRiskResponse, tags=["ML Risk"], dependencies=[Depends(verify_internal_key)])
    def predict_risk(payload: PredictRiskRequest, cfg: Settings = Depends(get_settings)) -> PredictRiskResponse:
        return predict_item_risk(payload, model_version=cfg.ml_model_version)

    return app


app = create_app()
