from __future__ import annotations

from typing import Any

import httpx

from app.storage import LocalStorage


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
        try:
            resp = httpx.post(
                url,
                headers=headers,
                json={"session_id": session_id, "items": items},
                timeout=self.timeout,
            )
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
