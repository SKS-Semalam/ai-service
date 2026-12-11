from __future__ import annotations

from typing import Any

import httpx

from app.storage import LocalStorage


def build_backend_order_payload(session_id: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    """Map extracted AI items to the normalized Back-End ERD structure (orders, shipper, consignee, items)."""
    first = items[0] if items else {}
    weights = [float(it["berat_kg"]) for it in items if it.get("berat_kg") is not None]
    gross_weight_kg = round(sum(weights), 2) if weights else None

    return {
        "session_id": session_id,
        "external_session_id": session_id,
        "gross_weight_kg": gross_weight_kg,
        "shipper": {
            "name": first.get("nama_pengirim"),
            "address": first.get("alamat_pengirim"),
            "phone": first.get("no_telp_pengirim"),
        },
        "consignee": {
            "name": first.get("nama_penerima"),
            "address": first.get("alamat_tujuan"),
            "phone": first.get("no_telp_penerima"),
            "postal_code": first.get("kode_pos_penerima"),
            "pccc": first.get("pccc"),
        },
        "items": [
            {
                "nama_barang": it.get("nama_barang"),
                "kategori": it.get("kategori"),
                "brand_info": it.get("brand_info"),
                "jumlah": it.get("jumlah"),
                "satuan": it.get("satuan"),
                "estimasi_nilai": it.get("estimasi_nilai"),
                "negara_tujuan": it.get("negara_tujuan"),
                "berat_kg": it.get("berat_kg"),
            }
            for it in items
        ],
    }


class BackendClient:
    """HTTP client that pushes completed orders from ai-service outbox to Express Back-End."""

    def __init__(
        self,
        base_url: str = "",
        order_endpoint: str = "/api/v1/orders",
        api_key: str = "",
        timeout: float = 10.0,
    ):
        self.base_url = base_url.strip().rstrip("/")
        self.order_endpoint = "/" + order_endpoint.strip().lstrip("/")
        self.api_key = api_key.strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def send_order(self, session_id: str, items: list[dict[str, Any]]) -> tuple[bool, str | None]:
        if not self.is_configured:
            return False, "BACKEND_API_URL belum dikonfigurasi."
        url = f"{self.base_url}{self.order_endpoint}"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Internal-Key"] = self.api_key
        payload = build_backend_order_payload(session_id, items)
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=self.timeout)
            if 200 <= resp.status_code < 300:
                return True, None
            return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def sync_outbox_item(
        self,
        storage: LocalStorage,
        outbox_id: int,
        session_id: str,
        items: list[dict[str, Any]],
    ) -> str:
        if not self.is_configured:
            return "pending"
        ok, err = self.send_order(session_id, items)
        if ok:
            storage.mark_synced(outbox_id)
            return "synced"
        storage.mark_failed(outbox_id, err or "Unknown error")
        return "failed"

    def retry_pending_orders(self, storage: LocalStorage, limit: int = 50) -> dict[str, Any]:
        pending = storage.get_pending_orders(limit=limit)
        if not self.is_configured:
            return {
                "configured": False,
                "attempted": 0,
                "synced": 0,
                "failed": 0,
                "queued": len(pending),
            }
        synced = 0
        failed = 0
        for row in pending:
            status = self.sync_outbox_item(
                storage,
                outbox_id=row["id"],
                session_id=row["session_id"],
                items=row["payload"]["items"],
            )
            if status == "synced":
                synced += 1
            else:
                failed += 1
        return {
            "configured": True,
            "attempted": len(pending),
            "synced": synced,
            "failed": failed,
            "queued": len(storage.get_pending_orders(limit=limit)),
        }
