import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.intent import load_intent_bundle, predict_intent
from app.llm import LLMOutput, LLMRouter
from app.main import create_app


class CountingFakeLLM:
    def __init__(self):
        self.calls = 0

    def generate(self, message: str, history: list[dict], pending_items: list[dict], rag_context: list[str]) -> LLMOutput:
        self.calls += 1
        return LLMOutput(
            reply="Baik Kak, kami bantu proses ya!",
            intent="order",
            items=[],
            escalate=False,
            model="fake-llm",
        )


def test_intent_model_loads():
    assert load_intent_bundle() is not None


@pytest.mark.parametrize(
    "text,expected_intent",
    [
        ("Mau kirim kimchi 1kg ke Korea Selatan", "order"),
        ("Berapa lama estimasi pengiriman ke Malaysia?", "faq"),
        ("Saya mau komplain paket saya rusak", "escalation"),
        ("Bagaimana cara membuat resep rendang?", "out_of_context"),
        ("Halo selamat pagi kak", "greeting"),
        ("Makasih banyak ya kak", "other"),
    ],
)
def test_predict_intent_6_classes(text: str, expected_intent: str):
    pred = predict_intent(text)
    assert pred is not None
    assert pred.intent == expected_intent
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.model_version


def test_hybrid_chat_fast_paths_and_llm_routing():
    fake_llm = CountingFakeLLM()
    app = create_app(llm_router=LLMRouter(primary=fake_llm, fallback=None))
    app.dependency_overrides[get_settings] = lambda: Settings(internal_api_key="test-key")
    client = TestClient(app)
    headers = {"X-Internal-Key": "test-key"}

    # 1. High-confidence out_of_context -> fast guardrail without calling LLM
    r_ooc = client.post("/chat", headers=headers, json={"session_id": "s1", "message": "Bagaimana cara membuat resep rendang daging sapi?"})
    assert r_ooc.status_code == 200
    assert r_ooc.json()["intent"] == "out_of_context"
    assert fake_llm.calls == 0

    # 2. High-confidence greeting -> fast warm greeting without calling LLM
    r_greet = client.post("/chat", headers=headers, json={"session_id": "s1", "message": "Halo admin GO Saudagar"})
    assert r_greet.status_code == 200
    assert r_greet.json()["intent"] == "greeting"
    assert fake_llm.calls == 0

    # 3. Order -> routed to LLM for extraction + natural reply
    r_order = client.post("/chat", headers=headers, json={"session_id": "s1", "message": "Mau kirim baju batik 3 pcs ke Korea"})
    assert r_order.status_code == 200
    assert fake_llm.calls == 1

    # 4. Active pending_items -> ALWAYS routed to LLM even for short text
    r_pending = client.post(
        "/chat",
        headers=headers,
        json={
            "session_id": "s1",
            "message": "Oke siap Dewi Lestari",
            "pending_items": [{"nama_barang": "Baju"}],
        },
    )
    assert r_pending.status_code == 200
    assert fake_llm.calls == 2
