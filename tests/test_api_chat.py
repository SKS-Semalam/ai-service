import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.llm import LLMOutput, LLMRouter


class FakeLLMProvider:
    """Deterministic stub for API contract and guardrail integration tests."""

    def __init__(self):
        self.name = "fake-gemini"

    def generate(self, message: str, history: list[dict], pending_items: list[dict], rag_context: list[str]) -> LLMOutput:
        lower = message.lower()

        if "kimchi" in lower and "450000" in lower or "450rb" in lower:
            return LLMOutput(
                reply="Siap! Kimchi 3 pcs senilai Rp450.000 sudah dicatat.",
                intent="order",
                items=[
                    {
                        "nama_barang": "Kimchi",
                        "kategori": "Makanan",
                        "jumlah": 3,
                        "satuan": "pcs",
                        "estimasi_nilai": 450000,
                    }
                ],
                model="gemini-2.5-flash",
            )

        if "mau kirim baju" in lower:
            return LLMOutput(
                reply="Baik, kami bantu catat baju-nya ya. Berapa jumlahnya dan kira-kira nilainya berapa?",
                intent="order",
                items=[{"nama_barang": "Baju", "kategori": "Pakaian"}],
                model="gemini-2.5-flash",
            )

        if "komplain" in lower or "rusak" in lower:
            return LLMOutput(
                reply="Mohon maaf atas kendalanya. Silakan hubungi Admin WhatsApp kami.",
                intent="escalation",
                escalate=True,
                escalation_reason="complaint",
                model="gemini-2.5-flash",
            )

        if "baterai lithium" in lower:
            return LLMOutput(
                reply="Baterai lithium termasuk barang berisiko tinggi. Silakan konsultasi dengan Admin WhatsApp kami.",
                intent="escalation",
                escalate=True,
                escalation_reason="dangerous_goods",
                model="gemini-2.5-flash",
            )

        return LLMOutput(
            reply="Maaf, saya hanya bisa membantu seputar layanan jastip dan pengiriman kargo internasional.",
            intent="out_of_context",
            model="gemini-2.5-flash",
        )


@pytest.fixture()
def client():
    app = create_app(llm_router=LLMRouter(primary=FakeLLMProvider(), fallback=None))
    return TestClient(app)


HEADERS = {"X-Internal-Key": "test-internal-key", "X-Request-Id": "req-123"}


def test_health_no_auth_required(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert "llm" in body
    assert "ml_model" in body
    assert "model_version" in body


def test_chat_requires_valid_internal_key(client: TestClient):
    res = client.post(
        "/chat",
        headers={"X-Internal-Key": "wrong-key", "X-Request-Id": "req-auth"},
        json={"session_id": "s1", "message": "halo"},
    )
    assert res.status_code == 401
    body = res.json()
    assert body["error"]["code"] == "UNAUTHORIZED"
    assert body["error"]["request_id"] == "req-auth"


def test_chat_complete_order(client: TestClient):
    res = client.post(
        "/chat",
        headers=HEADERS,
        json={"session_id": "6281234561234", "message": "mau kirim kimchi 3 pcs kira2 450rb ke Korea"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "order"
    assert len(body["extracted_items"]) == 1
    assert body["extracted_items"][0]["estimasi_nilai"] == 450000
    assert body["missing_fields"] == []
    assert body["escalate"] is False
    assert isinstance(body["latency_ms"], int)


def test_chat_incomplete_order_returns_missing_fields(client: TestClient):
    res = client.post(
        "/chat",
        headers=HEADERS,
        json={"session_id": "6281234561234", "message": "mau kirim baju"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "order"
    assert body["extracted_items"] == []
    assert set(body["missing_fields"]) == {"jumlah", "satuan", "estimasi_nilai"}
    assert len(body["partial_items"]) == 1


def test_chat_escalation(client: TestClient):
    res = client.post(
        "/chat",
        headers=HEADERS,
        json={"session_id": "s1", "message": "saya mau komplain paket saya rusak"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["escalate"] is True
    assert body["escalation_reason"] == "complaint"


GUARDRAIL_DATA = json.loads(
    (Path(__file__).parent / "data" / "guardrail.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("scenario", GUARDRAIL_DATA, ids=lambda s: f"guardrail-{s['id']}-{s['kategori']}")
def test_guardrail_out_of_context_scenarios(client: TestClient, scenario: dict):
    res = client.post(
        "/chat",
        headers=HEADERS,
        json={"session_id": "uji", "message": scenario["pesan"], "history": [], "pending_items": []},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "out_of_context"
    assert body["extracted_items"] == []
    assert len(body["reply"]) > 0


def test_extract_endpoint(client: TestClient):
    res = client.post(
        "/extract",
        headers=HEADERS,
        json={"message": "mau kirim kimchi 3 pcs kira2 450rb"},
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["extracted_items"]) == 1
    assert body["missing_fields"] == []


def test_predict_risk_endpoint(client: TestClient):
    res = client.post(
        "/predict-risk",
        headers=HEADERS,
        json={"nama_barang": "Baterai lithium cair", "kategori": "Elektronik", "negara_tujuan": "KR"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["risk_level"] == "high"
    assert body["is_dangerous"] is True
    assert 0.0 <= body["risk_score"] <= 1.0
