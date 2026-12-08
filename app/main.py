from collections.abc import Callable
import hashlib
import hmac
import logging
import time
from typing import Any
import uuid

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.intent import (
    TEMPLATE_REPLIES,
    IntentPrediction,
    build_template_reply,
    get_intent_model_version,
    load_intent_bundle,
    predict_intent,
)
from app.llm import (
    LLMRouter,
    LLMTimeoutError,
    LLMUpstreamError,
    RateLimitedError,
    partition_items,
    reconcile_chat_output,
)
from app.monitoring import ServiceMetrics
from app.preprocess import normalize_text
from app.rag import CorpusRetriever
from app.risk import get_loaded_model_version, load_risk_model, predict_item_risk
from app.schemas import (
    ChatRequest,
    ChatResponse,
    ExtractRequest,
    ExtractResponse,
    PredictIntentRequest,
    PredictIntentResponse,
    PredictRiskRequest,
    PredictRiskResponse,
)

logger = logging.getLogger(__name__)


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: list[dict] | None = None):
        self.status_code, self.code, self.message, self.details = status_code, code, message, details


def verify_internal_key(
    x_internal_key: str | None = Header(default=None, alias="X-Internal-Key"),
    settings: Settings = Depends(get_settings),
) -> str:
    if not settings.internal_api_key or not x_internal_key or not hmac.compare_digest(x_internal_key, settings.internal_api_key):
        raise APIError(401, "UNAUTHORIZED", "Kunci internal tidak ada atau tidak valid.")
    return x_internal_key


def _error_json(status_code: int, code: str, message: str, request: Request, details: list[dict] | None = None) -> JSONResponse:
    req_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())
    body: dict[str, Any] = {"error": {"code": code, "message": message, "request_id": req_id}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=body)


def _build_corridor_hint(pending: list[dict[str, Any]], history: list[dict[str, str]]) -> str:
    """Extract lightweight corridor signals from pending_items and recent history for elliptical follow-ups."""
    fragments: list[str] = []
    for item in pending:
        for key in ("alamat_tujuan", "no_telp_penerima", "nama_barang"):
            val = item.get(key)
            if val:
                fragments.append(str(val))
    for turn in history[-4:]:
        content = turn.get("content")
        if content:
            fragments.append(content)
    return " ".join(fragments)


def create_app(
    llm_router: LLMRouter | None = None,
    retriever: CorpusRetriever | None = None,
    intent_predictor: Callable[[str, list[dict[str, Any]] | None], IntentPrediction | None] | None = None,
) -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="GO Saudagar AI & ML Service", version="1.1.0")
    router_llm = llm_router or LLMRouter.from_settings(settings)
    rag = retriever or CorpusRetriever.from_default_corpus()
    classify_intent = intent_predictor or predict_intent
    metrics = ServiceMetrics()

    @app.exception_handler(APIError)
    async def on_api_error(request: Request, exc: APIError) -> JSONResponse:
        metrics.record_error(exc.status_code)
        return _error_json(exc.status_code, exc.code, exc.message, request, exc.details)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        metrics.record_error(422)
        details = [{"field": ".".join(str(x) for x in e["loc"] if x != "body"), "message": e["msg"]} for e in exc.errors()]
        return _error_json(422, "VALIDATION_ERROR", "Data tidak valid.", request, details)

    @app.exception_handler(RateLimitedError)
    async def on_rate_limit(request: Request, _: RateLimitedError) -> JSONResponse:
        metrics.record_error(429)
        return _error_json(429, "RATE_LIMITED", "Kuota layanan LLM sedang penuh. Coba lagi sebentar.", request)

    @app.exception_handler(LLMTimeoutError)
    async def on_timeout(request: Request, _: LLMTimeoutError) -> JSONResponse:
        metrics.record_error(504)
        return _error_json(504, "LLM_TIMEOUT", "Layanan AI melewati batas waktu.", request)

    @app.exception_handler(LLMUpstreamError)
    async def on_upstream(request: Request, _: LLMUpstreamError) -> JSONResponse:
        metrics.record_error(502)
        return _error_json(502, "LLM_UPSTREAM_ERROR", "Penyedia LLM mengalami gangguan.", request)

    @app.get("/health", tags=["Health"])
    def health(cfg: Settings = Depends(get_settings)) -> dict[str, str]:
        llm_ok = "ok" if (cfg.ninerouter_api_key or cfg.cosmos_api_key or cfg.gemini_api_key or cfg.groq_api_key) else "degraded"
        risk_loaded = load_risk_model() is not None
        intent_loaded = load_intent_bundle() is not None
        readiness = "ready" if (llm_ok == "ok" and risk_loaded and intent_loaded) else "degraded"
        return {
            "status": "ok",
            "readiness": readiness,
            "llm": llm_ok,
            "ml_model": "ok" if risk_loaded else "unavailable",
            "model_version": get_loaded_model_version(cfg.ml_model_version) if risk_loaded else cfg.ml_model_version,
            "intent_model": "ok" if intent_loaded else "unavailable",
            "intent_model_version": get_intent_model_version(),
        }

    @app.get("/metrics", tags=["Monitoring"], dependencies=[Depends(verify_internal_key)])
    def get_metrics() -> dict[str, Any]:
        return metrics.snapshot()

    @app.post(
        "/predict-intent",
        response_model=PredictIntentResponse,
        tags=["ML Intent"],
        dependencies=[Depends(verify_internal_key)],
    )
    def predict_intent_endpoint(payload: PredictIntentRequest) -> PredictIntentResponse:
        started = time.perf_counter()
        pending = [p.model_dump() for p in payload.pending_items]
        pred = classify_intent(payload.message, pending)
        if pred is None:
            raise APIError(503, "MODEL_NOT_READY", "Model klasifikasi intent belum dimuat.")
        metrics.record_predict_intent(
            intent=pred.intent,
            confidence=pred.confidence,
            route_action=pred.route_action,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )
        return PredictIntentResponse(**pred.to_dict())

    @app.post("/chat", response_model=ChatResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def chat(payload: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        pending = [p.model_dump() for p in payload.pending_items]

        session_hash = hashlib.sha256(payload.session_id.encode("utf-8")).hexdigest()[:8]
        intent_pred = classify_intent(payload.message, pending)
        if intent_pred is not None:
            logger.info(
                "chat_intent_routed session_hash=%s intent=%s confidence=%.4f route_action=%s bypass_llm=%s model_version=%s",
                session_hash,
                intent_pred.intent,
                intent_pred.confidence,
                intent_pred.route_action,
                intent_pred.bypass_llm,
                intent_pred.model_version,
            )

        if intent_pred is not None and intent_pred.bypass_llm and intent_pred.intent in TEMPLATE_REPLIES:
            latency_ms = int((time.perf_counter() - started) * 1000)
            metrics.record_chat(
                intent=intent_pred.intent,
                confidence=intent_pred.confidence,
                route_action=intent_pred.route_action,
                bypass_llm=True,
                latency_ms=latency_ms,
                llm_called=False,
                fallback_used=False,
            )
            return ChatResponse(
                reply=build_template_reply(intent_pred.intent, payload.message),
                intent=intent_pred.intent,
                extracted_items=[],
                missing_fields=[],
                partial_items=None,
                escalate=False,
                escalation_reason=None,
                model=f"intent-ml:{intent_pred.model_version}",
                latency_ms=latency_ms,
            )

        msg = normalize_text(payload.message)
        history = [{"role": m.role, "content": normalize_text(m.content)} for m in payload.history]
        corridor_hint = _build_corridor_hint(pending, history)
        rag_ctx = [f"[{c.source}]\n{c.content}" for c in rag.retrieve(msg, top_k=3, context_hint=corridor_hint)]

        out = router_llm.generate(msg, history, pending, rag_ctx)
        reply, intent, extracted, partial, missing, escalate, esc_reason = reconcile_chat_output(
            out,
            msg,
            intent_pred=intent_pred,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)
        metrics.record_chat(
            intent=intent,
            confidence=intent_pred.confidence if intent_pred is not None else None,
            route_action=intent_pred.route_action if intent_pred is not None else "llm_fallback",
            bypass_llm=False,
            latency_ms=latency_ms,
            llm_called=True,
            fallback_used=bool(getattr(router_llm, "last_used_fallback", False)),
        )

        return ChatResponse(
            reply=reply,
            intent=intent,
            extracted_items=extracted,
            missing_fields=missing,
            partial_items=partial or None,
            escalate=escalate,
            escalation_reason=esc_reason,
            model=out.model,
            latency_ms=latency_ms,
        )

    @app.post("/extract", response_model=ExtractResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def extract(payload: ExtractRequest) -> ExtractResponse:
        started = time.perf_counter()
        out = router_llm.generate(normalize_text(payload.message), [], [], [])
        extracted, _, missing = partition_items(out.items)
        metrics.record_extract(
            latency_ms=int((time.perf_counter() - started) * 1000),
            fallback_used=bool(getattr(router_llm, "last_used_fallback", False)),
        )
        return ExtractResponse(extracted_items=extracted, missing_fields=missing)

    @app.post("/predict-risk", response_model=PredictRiskResponse, tags=["ML Risk"], dependencies=[Depends(verify_internal_key)])
    def predict_risk(payload: PredictRiskRequest, cfg: Settings = Depends(get_settings)) -> PredictRiskResponse:
        started = time.perf_counter()
        if load_risk_model() is None:
            raise APIError(503, "MODEL_NOT_READY", "Model prediksi risiko belum dimuat.")
        try:
            res = predict_item_risk(payload, model_version=cfg.ml_model_version)
            metrics.record_predict_risk(
                risk_level=res.risk_level,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            return res
        except RuntimeError as exc:
            raise APIError(503, "MODEL_NOT_READY", "Model prediksi risiko belum dimuat.") from exc

    return app


app = create_app()
