from fastapi.testclient import TestClient
import httpx

from app.backend_client import BackendClient
from app.config import Settings, get_settings
from app.llm import LLMOutput, LLMRouter
from app.main import create_app
from app.storage import LocalStorage


class MultiTurnFakeLLM:
    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, message: str, history: list[dict], pending_items: list[dict], rag_context: list[str]) -> LLMOutput:
        self.calls.append({"message": message, "history": history, "pending_items": pending_items})
        if len(self.calls) == 1:
            return LLMOutput(
                reply="Baik Kak, mohon lengkapi data penerima dan pengirim ya.",
                intent="order",
                items=[{"nama_barang": "Kopi Gayo 2 bungkus"}],
                escalate=False,
                model="fake-llm",
            )
        return LLMOutput(
            reply="Semua data sudah lengkap!",
            intent="order",
            items=[
                {
                    "nama_barang": "Kopi Gayo 2 bungkus",
                    "kategori": "Makanan",
                    "jumlah": 2,
                    "satuan": "pack",
                    "estimasi_nilai": 180000,
                    "negara_tujuan": "KR",
                    "nama_pengirim": "Budi",
                    "alamat_pengirim": "Jl. Sudirman 10 Jakarta",
                    "nama_penerima": "Kim Minho",
                    "alamat_tujuan": "Gangnam-gu Seoul",
                    "no_telp_penerima": "+821012345678",
                    "berat_kg": 1.2,
                }
            ],
            escalate=False,
            model="fake-llm",
        )


def test_storage_persists_session_masks_pii_and_syncs_to_backend(tmp_path, monkeypatch):
    db_path = str(tmp_path / "ai_test.db")
    storage = LocalStorage(db_path=db_path)
    sent_requests: list[dict] = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent_requests.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(201, json={"ok": True, "order_id": "ORD-001"})

    monkeypatch.setattr(httpx, "post", fake_post)

    fake_llm = MultiTurnFakeLLM()
    backend = BackendClient(base_url="https://api.example.com", order_endpoint="/api/v1/orders", api_key="be-secret")
    app = create_app(
        llm_router=LLMRouter(primary=fake_llm, fallback=None),
        storage=storage,
        backend_client=backend,
    )
    app.dependency_overrides[get_settings] = lambda: Settings(internal_api_key="test-key")
    client = TestClient(app)
    headers = {"X-Internal-Key": "test-key"}

    # Turn 1: incomplete order -> saved to chat_sessions, NOT pushed to Back-End yet
    r1 = client.post(
        "/chat",
        headers=headers,
        json={"session_id": "wa-001", "message": "Mau kirim Kopi Gayo 2 bungkus, kontak saya 081234567890"},
    )
    assert r1.status_code == 200
    assert len(sent_requests) == 0

    # Turn 2: caller does NOT pass history/pending_items -> loaded automatically from SQLite!
    r2 = client.post(
        "/chat",
        headers=headers,
        json={"session_id": "wa-001", "message": "Pengirim Budi Jl. Sudirman 10 Jakarta, penerima Kim Minho Gangnam-gu Seoul +821012345678"},
    )
    assert r2.status_code == 200
    assert len(r2.json()["extracted_items"]) == 1

    # Verify LLM on Turn 2 received stored history and pending_items from Turn 1
    assert len(fake_llm.calls[1]["history"]) == 2
    assert fake_llm.calls[1]["pending_items"][0]["nama_barang"] == "Kopi Gayo 2 bungkus"

    # Verify Back-End API was hit with ERD-aligned payload and outbox is marked synced
    assert len(sent_requests) == 1
    assert sent_requests[0]["url"] == "https://api.example.com/api/v1/orders"
    assert sent_requests[0]["headers"]["X-Internal-Key"] == "be-secret"
    assert sent_requests[0]["json"]["session_id"] == "wa-001"
    assert sent_requests[0]["json"]["gross_weight_kg"] == 1.2
    assert sent_requests[0]["json"]["shipper"]["name"] == "Budi"
    assert sent_requests[0]["json"]["consignee"]["name"] == "Kim Minho"
    assert sent_requests[0]["json"]["items"][0]["kategori"] == "Makanan"

    outbox = client.get("/storage/outbox", headers=headers).json()
    assert outbox["chat_logs"] == 2
    assert outbox["outbox_counts"]["synced"] == 1
    assert outbox["orders"][0]["sync_status"] == "synced"

    # Verify PII (phones, names, addresses) was masked in chat_logs, while Back-End still got real data
    rows = storage._conn.execute("SELECT user_message_masked, bot_reply FROM chat_logs ORDER BY id ASC").fetchall()
    assert "[PHONE]" in rows[0]["user_message_masked"]
    assert "081234567890" not in rows[0]["user_message_masked"]
    assert "Jl. Sudirman 10 Jakarta" not in rows[1]["user_message_masked"]
    assert "Kim Minho" not in rows[1]["user_message_masked"]
    assert "+821012345678" not in rows[1]["user_message_masked"]
    assert "[SENDER_ADDRESS]" in rows[1]["user_message_masked"]
    assert "[CONSIGNEE_NAME]" in rows[1]["user_message_masked"]


def test_outbox_queues_on_backend_failure_and_retries_successfully(tmp_path, monkeypatch):
    storage = LocalStorage(db_path=str(tmp_path / "retry_test.db"))
    should_fail = {"flag": True}

    def fake_post(url, headers=None, json=None, timeout=None):
        if should_fail["flag"]:
            return httpx.Response(503, text="backend sleeping")
        return httpx.Response(200, json={"saved": True})

    monkeypatch.setattr(httpx, "post", fake_post)

    class CompleteLLM:
        def generate(self, message, history, pending_items, rag_context):
            return LLMOutput(
                reply="Order dicatat!",
                intent="order",
                items=[
                    {
                        "nama_barang": "Batik 2 pcs",
                        "kategori": "Pakaian",
                        "jumlah": 2,
                        "satuan": "pcs",
                        "estimasi_nilai": 350000,
                        "negara_tujuan": "MY",
                        "nama_pengirim": "Siti",
                        "alamat_pengirim": "Jl. Dago 5 Bandung",
                        "nama_penerima": "Aisyah",
                        "alamat_tujuan": "Jalan Bukit Bintang KL",
                        "no_telp_penerima": "+60123456789",
                    }
                ],
                escalate=False,
                model="fake-llm",
            )

    backend = BackendClient(base_url="https://api.example.com", order_endpoint="/api/v1/orders")
    app = create_app(
        llm_router=LLMRouter(primary=CompleteLLM(), fallback=None),
        storage=storage,
        backend_client=backend,
    )
    app.dependency_overrides[get_settings] = lambda: Settings(internal_api_key="test-key")
    client = TestClient(app)
    headers = {"X-Internal-Key": "test-key"}

    res = client.post("/chat", headers=headers, json={"session_id": "wa-002", "message": "kirim batik"})
    assert res.status_code == 200  # Chat still succeeds even if Back-End is temporarily down

    outbox_before = client.get("/storage/outbox", headers=headers).json()
    assert outbox_before["outbox_counts"]["failed"] == 1
    assert outbox_before["orders"][0]["attempts"] == 1

    # Now Back-End recovers -> retry-sync pushes queued order
    should_fail["flag"] = False
    retry_res = client.post("/storage/retry-sync", headers=headers)
    assert retry_res.status_code == 200
    assert retry_res.json()["synced"] == 1
    assert retry_res.json()["failed"] == 0

    outbox_after = client.get("/storage/outbox", headers=headers).json()
    assert outbox_after["outbox_counts"]["synced"] == 1
    assert outbox_after["orders"][0]["attempts"] == 2
