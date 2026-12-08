"""End-to-end live verification via FastAPI TestClient (intent-v5 + RAG + 9Router -> Cosmos -> Gemini + /metrics)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402


def main() -> None:
    settings = get_settings()
    if not settings.internal_api_key:
        print("ERROR: INTERNAL_API_KEY belum diisi di .env", file=sys.stderr)
        sys.exit(1)
    if not (settings.ninerouter_api_key or settings.cosmos_api_key or settings.gemini_api_key or settings.groq_api_key):
        print("ERROR: Belum ada API key LLM yang diisi di .env", file=sys.stderr)
        sys.exit(1)

    app = create_app()
    client = TestClient(app)
    headers = {"X-Internal-Key": settings.internal_api_key, "X-Request-Id": "live-e2e-intent-v5"}

    health = client.get("/health").json()
    print("=== 0. GET /health ===")
    print(json.dumps(health, indent=2, ensure_ascii=False))

    results: list[dict[str, Any]] = []

    def check_predict_intent(label: str, message: str, pending: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        res = client.post("/predict-intent", headers=headers, json={"message": message, "pending_items": pending or []})
        body = res.json()
        print(f"\n=== {label} (HTTP {res.status_code}) ===")
        print(json.dumps(body, indent=2, ensure_ascii=False))
        results.append({"label": label, "endpoint": "/predict-intent", "status_code": res.status_code, "response": body})
        return body

    def send_chat(
        label: str,
        message: str,
        history: list[dict[str, str]] | None = None,
        pending: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "session_id": "live-demo-intent-v5",
            "message": message,
            "history": history or [],
            "pending_items": pending or [],
        }
        res = client.post("/chat", headers=headers, json=payload)
        try:
            body: dict[str, Any] = res.json()
        except Exception:
            body = {"raw_error": f"Non-JSON HTTP {res.status_code}"}
        print(f"\n=== {label} (HTTP {res.status_code}) ===")
        print(f"User    : {message}")
        if res.status_code == 200:
            print(f"Intent  : {body['intent']} | Model: {body['model']} | Latency: {body['latency_ms']} ms")
            print(f"Reply   : {body['reply']}")
            if body.get("extracted_items"):
                print(f"Extracted: {json.dumps(body['extracted_items'], ensure_ascii=False)}")
            if body.get("missing_fields"):
                print(f"Missing : {body['missing_fields']}")
            if body.get("escalate"):
                print(f"Escalate: {body['escalate']} ({body.get('escalation_reason')})")
        else:
            print(f"Error   : {body}")
        results.append({"label": label, "endpoint": "/chat", "status_code": res.status_code, "message": message, "response": body})
        time.sleep(0.5)
        return body

    # 1. Direct /predict-intent + State Guard
    check_predict_intent("1a. Predict Intent Order", "Mau kirim keripik tempe 3 pcs ke Seoul penerima Kim Min-jun")
    check_predict_intent(
        "1b. Predict Intent State Guard",
        "Halo min",
        pending=[{"nama_barang": "Keripik tempe 3 pcs"}],
    )

    # 2. Greeting Bypass (0 LLM call)
    send_chat("2. Greeting Bypass (intent-v5)", "Assalamualaikum min, selamat sore")

    # 3. Out-of-Context Guardrail Bypass (0 LLM call)
    send_chat("3. Out-of-Context Bypass (intent-v5)", "Bagaimana resep rendang daging sapi?")

    # 4. Live RAG FAQ Korea
    send_chat(
        "4. Live RAG FAQ Korea",
        "Apakah boleh kirim rendang daging sapi kemasan pabrik ke Korea Selatan?",
    )

    # 5. Live Multi-Turn Order Extraction + State Guard
    t1 = send_chat(
        "5a. Multi-Turn Order Turn 1 (Partial)",
        "Mau kirim keripik tempe 3 pcs ke Seoul, penerima Kim Min-jun",
    )
    partial_1 = t1.get("partial_items") or [{"nama_barang": "Keripik tempe 3 pcs", "nama_penerima": "Kim Min-jun"}]
    hist_1 = [
        {"role": "user", "content": "Mau kirim keripik tempe 3 pcs ke Seoul, penerima Kim Min-jun"},
        {"role": "assistant", "content": str(t1.get("reply") or "Boleh info pengirim, alamat tujuan, dan nomor HP penerima?")[:1900]},
    ]
    send_chat(
        "5b. Multi-Turn Order Turn 2 (Complete 6 Fields)",
        "Pengirim Budi Santoso Jl. Sudirman No. 10 Jakarta, alamat tujuan Gangnam-gu Seoul Korea Selatan, no hp +821012345678",
        history=hist_1,
        pending=partial_1,
    )

    # 6. Live Escalation
    send_chat(
        "6. Live Escalation (Complaint)",
        "Paket saya ke Seoul sudah 2 minggu tertahan di bea cukai, tolong hubungkan admin",
    )

    metrics = client.get("/metrics", headers=headers).json()
    print("\n=== 7. GET /metrics ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    out_path = Path(__file__).parent / "live_chat_faq_report.json"
    out_path.write_text(
        json.dumps({"health": health, "cases": results, "metrics": metrics}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nReport saved to {out_path}")

    failed = [r for r in results if r["status_code"] != 200]
    if failed:
        print(f"ERROR: {len(failed)} live cases returned non-200 status!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
