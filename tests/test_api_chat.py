import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.main import create_app
from app.llm import LLMOutput, LLMRouter


class FakeLLMProvider:
    """Deterministic stub for API contract and guardrail integration tests."""

    def generate(self, message: str, history: list[dict], pending_items: list[dict], rag_context: list[str]) -> LLMOutput:
        lower = message.lower()

        if "kimchi" in lower and "budi" in lower:
            return LLMOutput(
                reply="Siap! Data pengiriman Kimchi dari Budi ke Min-jun sudah dicatat.",
                intent="order",
                items=[
                    {
                        "nama_barang": "Kimchi 1kg",
                        "kategori": "Makanan",
                        "jumlah": 1,
                        "satuan": "kg",
                        "estimasi_nilai": 250000,
                        "negara_tujuan": "KR",
                        "nama_pengirim": "Budi Santoso",
                        "alamat_pengirim": "Jl. Sudirman No. 10, Jakarta",
                        "nama_penerima": "Kim Min-jun",
                        "alamat_tujuan": "Gangnam-gu, Seoul, Korea Selatan",
                        "no_telp_penerima": "+821012345678",
                    }
                ],
                model="gemini-2.5-flash",
            )

        if "mau kirim baju" in lower:
            return LLMOutput(
                reply="Baik, kami bantu catat pengiriman baju. Boleh info nama & alamat pengirim, serta nama, alamat, dan nomor telepon penerima?",
                intent="order",
                items=[{"nama_barang": "Baju"}],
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

        return LLMOutput(
            reply="Maaf, saya hanya bisa membantu seputar layanan jastip dan pengiriman kargo internasional.",
            intent="out_of_context",
            model="gemini-2.5-flash",
        )


@pytest.fixture()
def client():
    app = create_app(llm_router=LLMRouter(primary=FakeLLMProvider(), fallback=None))
    app.dependency_overrides[get_settings] = lambda: Settings(internal_api_key="test-internal-key")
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
        json={
            "session_id": "6281234561234",
            "message": "Mau kirim Kimchi 1kg, pengirim Budi Santoso Jl. Sudirman No. 10 Jakarta, penerima Kim Min-jun Gangnam-gu Seoul Korea Selatan no hp +821012345678",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["intent"] == "order"
    assert len(body["extracted_items"]) == 1
    item = body["extracted_items"][0]
    assert item["nama_barang"] == "Kimchi 1kg"
    assert item["nama_pengirim"] == "Budi Santoso"
    assert item["nama_penerima"] == "Kim Min-jun"
    assert item["no_telp_penerima"] == "+821012345678"
    assert body["missing_fields"] == []
    assert body["escalate"] is False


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
    assert set(body["missing_fields"]) == {
        "kategori",
        "jumlah",
        "satuan",
        "estimasi_nilai",
        "negara_tujuan",
        "nama_pengirim",
        "alamat_pengirim",
        "nama_penerima",
        "alamat_tujuan",
        "no_telp_penerima",
    }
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
        json={"message": "mau kirim kimchi, pengirim Budi Jl Sudirman Jakarta, penerima Min-jun Seoul, hp +821012345678"},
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
