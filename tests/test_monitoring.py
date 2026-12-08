"""Tests for telemetry, drift metrics (/metrics), LLM fallback counter, reconciliation, and /health readiness."""

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.intent import IntentPrediction
from app.llm import LLMOutput, LLMRouter, RateLimitedError, reconcile_chat_output
from app.main import create_app

HEADERS = {"X-Internal-Key": "test-internal-key"}


def _make_pred(
    intent: str,
    confidence: float,
    route_action: str,
    bypass_llm: bool,
) -> IntentPrediction:
    return IntentPrediction(
        intent=intent,  # type: ignore[arg-type]
        confidence=confidence,
        probabilities={intent: confidence},
        preprocessed_text="stub",
        is_low_confidence=confidence < 0.45,
        confidence_threshold=0.45,
        route_action=route_action,  # type: ignore[arg-type]
        bypass_llm=bypass_llm,
        model_version="intent-v3",
    )


def test_metrics_requires_internal_key() -> None:
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="test-internal-key")
    client = TestClient(app)

    res = client.get("/metrics")
    assert res.status_code == 401


def test_metrics_records_chat_bypass_llm_predict_intent_and_risk() -> None:
    class StubPrimary:
        def generate(self, message, history, pending_items, rag_context):
            return LLMOutput(reply="Estimasi 5-10 hari kerja Kak.", intent="faq", items=[], model="stub-primary")

    def stub_intent(msg: str, pending: list | None):
        if "halo" in msg.lower():
            return _make_pred("greeting", 0.92, "template_bypass", True)
        return _make_pred("faq", 0.45, "llm_fallback", False)

    app = create_app(llm_router=LLMRouter(primary=StubPrimary()), intent_predictor=stub_intent)
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="test-internal-key")
    client = TestClient(app)

    r1 = client.post("/chat", headers=HEADERS, json={"session_id": "s1", "message": "Halo"})
    r2 = client.post("/chat", headers=HEADERS, json={"session_id": "s2", "message": "estimasi ke korea?"})
    r3 = client.post("/predict-intent", headers=HEADERS, json={"message": "estimasi ke korea?"})
    r4 = client.post(
        "/predict-risk",
        headers=HEADERS,
        json={"nama_barang": "Keripik tempe", "kategori": "makanan", "negara_tujuan": "KR"},
    )
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 200
    assert r4.status_code == 200

    snap = client.get("/metrics", headers=HEADERS).json()
    assert snap["requests_by_endpoint"]["chat"] == 2
    assert snap["requests_by_endpoint"]["predict_intent"] == 1
    assert snap["requests_by_endpoint"]["predict_risk"] == 1
    assert snap["bypass_rate_pct"] == 50.0
    assert snap["llm_calls_total"] == 1
    assert snap["llm_fallback_triggered_total"] == 0
    assert snap["low_confidence_count"] == 2
    assert snap["low_confidence_rate_pct"] == 66.67
    assert snap["latency_ms"]["chat"]["count"] == 2
    assert snap["latency_ms"]["chat"]["p95"] >= snap["latency_ms"]["chat"]["p50"]


def test_metrics_counts_llm_fallback_when_primary_rate_limited() -> None:
    class FailingPrimary:
        def generate(self, message, history, pending_items, rag_context):
            raise RateLimitedError("429")

    class HealthyFallback:
        def generate(self, message, history, pending_items, rag_context):
            return LLMOutput(reply="Balasan cadangan.", intent="faq", items=[], model="fallback-llm")

    def stub_low_conf(msg: str, pending: list | None):
        return _make_pred("faq", 0.52, "llm_fallback", False)

    app = create_app(
        llm_router=LLMRouter(primary=FailingPrimary(), fallback=HealthyFallback()),
        intent_predictor=stub_low_conf,
    )
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="test-internal-key")
    client = TestClient(app)

    res = client.post("/chat", headers=HEADERS, json={"session_id": "s1", "message": "tanya ongkir"})
    assert res.status_code == 200
    assert res.json()["model"] == "fallback-llm"

    snap = client.get("/metrics", headers=HEADERS).json()
    assert snap["llm_calls_total"] == 1
    assert snap["llm_fallback_triggered_total"] == 1


def test_health_reports_readiness_ready_vs_degraded() -> None:
    app = create_app()
    client = TestClient(app)

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="k")
    degraded = client.get("/health").json()
    assert degraded["status"] == "ok"
    assert degraded["readiness"] == "degraded"

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="k", ninerouter_api_key="nr-key")
    assert client.get("/health").json()["readiness"] == "ready"

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="k", cosmos_api_key="cos-key")
    assert client.get("/health").json()["readiness"] == "ready"

    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, internal_api_key="k", gemini_api_key="gem-key")
    assert client.get("/health").json()["readiness"] == "ready"


def test_reconcile_chat_output_guards_false_completion_and_high_conf_escalation() -> None:
    out_false_done = LLMOutput(
        reply="Siap Kak, data pengiriman sudah dicatat lengkap.",
        intent="order",
        items=[{"nama_barang": "Keripik tempe 3 pcs"}],
        model="stub",
    )
    reply, intent, extracted, partial, missing, escalate, reason = reconcile_chat_output(
        out_false_done,
        "Mau kirim keripik tempe 3 pcs",
    )
    assert intent == "order"
    assert extracted == []
    assert len(partial) == 1
    assert len(missing) == 5
    assert "belum lengkap" in reply.lower()
    assert escalate is False
    assert reason is None

    out_esc = LLMOutput(
        reply="Baik Kak, kami teruskan ke tim terkait.",
        intent="other",
        items=[],
        escalate=False,
        model="stub",
    )
    pred_esc = _make_pred("escalation", 0.91, "escalate", False)
    _, esc_intent, _, _, _, esc_flag, esc_reason = reconcile_chat_output(
        out_esc,
        "Paket saya rusak dan bocor saat tiba",
        intent_pred=pred_esc,
    )
    assert esc_intent == "escalation"
    assert esc_flag is True
    assert esc_reason == "complaint"
