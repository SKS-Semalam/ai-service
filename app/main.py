import hmac
import random
import time
import uuid
from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.backend_client import BackendClient
from app.config import Settings, get_settings
from app.intent import get_intent_thresholds, predict_intent
from app.llm import LLMRouter, LLMTimeoutError, LLMUpstreamError, RateLimitedError, partition_items
from app.preprocess import normalize_text
from app.rag import CorpusRetriever
from app.risk import get_loaded_model_version, load_risk_model, predict_item_risk
from app.schemas import ChatRequest, ChatResponse, ExtractRequest, ExtractResponse, PredictRiskRequest, PredictRiskResponse
from app.storage import LocalStorage


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: list[dict] | None = None):
        self.status_code, self.code, self.message, self.details = status_code, code, message, details


_GREETING_REPLIES = (
    "Halo Kak! Selamat datang di GO Saudagar. Ada rencana kirim barang ke Korea Selatan atau Malaysia hari ini?",
    "Hai Kak, halo! Dengan admin GO Saudagar di sini. Mau tanya aturan kirim atau langsung catat pesanan ke Korea/Malaysia?",
    "Halo Kak! Ada yang bisa kami bantu seputar pengiriman kargo dan jastip ke Korea Selatan atau Malaysia?",
    "Selamat datang di GO Saudagar, Kak! Silakan info kalau mau cek barang kiriman atau buat pesanan baru ya.",
    "Hai Kak! Siap bantu nih. Mau kirim paket ke Korea Selatan/Malaysia atau mau tanya-tanya dulu?",
    "Halo Kak, salam kenal dari GO Saudagar! Boleh ceritakan mau kirim barang apa dan ke mana?",
)

_OOC_REPLIES = (
    "Maaf Kak, saya hanya bisa membantu seputar layanan jastip dan pengiriman kargo internasional GO Saudagar (Korea Selatan & Malaysia). Ada barang yang mau dikirim?",
    "Waduh, untuk topik itu di luar cakupan layanan kami ya Kak. Saya khusus bantu urusan kirim barang & jastip ke Korea Selatan atau Malaysia.",
    "Maaf ya Kak, pertanyaan tersebut di luar layanan GO Saudagar. Kalau ada yang ingin ditanyakan soal kirim paket ke Korea atau Malaysia, silakan kabari ya!",
    "Mohon maaf Kak, saya hanya menangani info dan pemesanan kargo/jastip Indonesia ke Korea Selatan dan Malaysia. Ada pengiriman yang ingin dibantu?",
    "Maaf Kak, saya kurang bisa bantu untuk hal itu karena fokus di layanan pengiriman GO Saudagar ke Korea Selatan & Malaysia. Ada paket yang mau dikirim hari ini?",
    "Untuk topik di luar pengiriman barang, mohon maaf belum bisa saya bantu ya Kak. Kalau mau cek regulasi atau order jastip Korea/Malaysia, saya siap bantu!",
)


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


def create_app(
    llm_router: LLMRouter | None = None,
    retriever: CorpusRetriever | None = None,
    storage: LocalStorage | None = None,
    backend_client: BackendClient | None = None,
) -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="GO Saudagar AI & ML Service", version="1.0.0")
    router_llm = llm_router or LLMRouter.from_settings(settings)
    rag = retriever or CorpusRetriever.from_default_corpus()
    store = storage or LocalStorage(settings.storage_db_path)
    backend = backend_client or BackendClient(
        base_url=settings.backend_api_url,
        order_endpoint=settings.backend_order_endpoint,
        api_key=settings.backend_api_key,
        timeout=settings.backend_timeout_seconds,
    )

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
        ml_ok = "ok" if load_risk_model() is not None else "degraded"
        return {
            "status": "ok",
            "llm": llm_ok,
            "ml_model": ml_ok,
            "model_version": get_loaded_model_version(cfg.ml_model_version),
            "storage": "ok",
            "backend_sync": "configured" if backend.is_configured else "queued_only",
        }

    @app.post("/chat", response_model=ChatResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def chat(payload: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        msg = normalize_text(payload.message)
        stored_history, stored_pending = store.get_session(payload.session_id)
        history = (
            [{"role": m.role, "content": normalize_text(m.content)} for m in payload.history]
            if payload.history
            else stored_history
        )
        pending = [p.model_dump() for p in payload.pending_items] if payload.pending_items else stored_pending

        def _persist(resp: ChatResponse) -> ChatResponse:
            new_history = (history + [{"role": "user", "content": msg}, {"role": "assistant", "content": resp.reply}])[-10:]
            if resp.extracted_items:
                new_pending: list[dict] = []
            elif resp.partial_items is not None:
                new_pending = [p.model_dump() for p in resp.partial_items]
            else:
                new_pending = pending

            pii_context: dict | None = None
            if resp.extracted_items:
                pii_context = resp.extracted_items[0].model_dump()
            elif resp.partial_items:
                pii_context = resp.partial_items[0].model_dump()
            elif pending:
                pii_context = pending[0]

            store.save_session(payload.session_id, new_history, new_pending)
            store.log_chat(
                payload.session_id,
                payload.message,
                resp.reply,
                resp.intent,
                resp.model,
                resp.latency_ms,
                resp.escalate,
                resp.escalation_reason,
                pii_context=pii_context,
            )
            if resp.extracted_items:
                items_dicts = [item.model_dump() for item in resp.extracted_items]
                outbox_id = store.enqueue_order(payload.session_id, items_dicts)
                backend.sync_outbox_item(store, outbox_id, payload.session_id, items_dicts)
            return resp

        bypass_th, specialist_th = get_intent_thresholds()
        ml_intent, ml_conf, intent_ver = predict_intent(msg)
        if not pending and ml_conf >= max(bypass_th, 0.75):
            if ml_intent == "out_of_context":
                return _persist(
                    ChatResponse(
                        reply=random.choice(_OOC_REPLIES),
                        intent="out_of_context",
                        model=intent_ver,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                    )
                )
            if ml_intent == "greeting":
                return _persist(
                    ChatResponse(
                        reply=random.choice(_GREETING_REPLIES),
                        intent="greeting",
                        model=intent_ver,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                    )
                )

        rag_query = msg
        if history and len(msg.split()) <= 8:
            recent_user_msgs = [h["content"] for h in history if h.get("role") == "user"][-2:]
            if recent_user_msgs:
                rag_query = " ".join(recent_user_msgs + [msg])

        rag_ctx = [f"[{c.source}]\n{c.content}" for c in rag.retrieve(rag_query, top_k=3)]
        if not rag_ctx and ml_intent == "faq" and ml_conf >= specialist_th:
            rag_ctx = [
                "[SYSTEM_GROUNDING]\nInformasi yang ditanyakan tidak ditemukan pada dokumen FAQ/regulasi. "
                "Jangan mengarang tarif, alamat, jam operasional, atau kebijakan; sampaikan informasi belum tersedia dan tawarkan eskalasi ke Admin."
            ]

        out = router_llm.generate(msg, history, pending, rag_ctx)
        extracted, partial, missing = partition_items(out.items)
        if out.intent == "out_of_context":
            extracted, partial, missing = [], [], []

        escalate = out.escalate or (ml_conf >= specialist_th and ml_intent == "escalation")
        escalation_reason = out.escalation_reason or ("complaint" if escalate else None)

        return _persist(
            ChatResponse(
                reply=out.reply,
                intent=out.intent,
                extracted_items=extracted,
                missing_fields=missing,
                partial_items=partial or None,
                escalate=escalate,
                escalation_reason=escalation_reason,
                model=out.model,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        )

    @app.get("/storage/outbox", tags=["Storage"], dependencies=[Depends(verify_internal_key)])
    def list_outbox() -> dict:
        return store.list_outbox()

    @app.post("/storage/retry-sync", tags=["Storage"], dependencies=[Depends(verify_internal_key)])
    def retry_sync() -> dict:
        return backend.retry_pending_orders(store)

    @app.post("/extract", response_model=ExtractResponse, tags=["Gen AI"], dependencies=[Depends(verify_internal_key)])
    def extract(payload: ExtractRequest) -> ExtractResponse:
        out = router_llm.generate(normalize_text(payload.message), [], [], [])
        extracted, _, missing = partition_items(out.items)
        return ExtractResponse(extracted_items=extracted, missing_fields=missing)

    @app.post("/predict-risk", response_model=PredictRiskResponse, tags=["ML Risk"], dependencies=[Depends(verify_internal_key)])
    def predict_risk(payload: PredictRiskRequest, cfg: Settings = Depends(get_settings)) -> PredictRiskResponse:
        try:
            return predict_item_risk(payload, model_version=cfg.ml_model_version)
        except RuntimeError as exc:
            raise APIError(503, "MODEL_NOT_READY", "Model deteksi risiko belum siap.") from exc

    return app


app = create_app()
