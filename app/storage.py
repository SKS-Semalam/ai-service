from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

from app.preprocess import mask_pii


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalStorage:
    """Thread-safe SQLite storage for chat sessions, masked logs, and Back-End order outbox."""

    def __init__(self, db_path: str = "data/ai_service.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    history_json TEXT NOT NULL,
                    pending_items_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_message_masked TEXT NOT NULL,
                    bot_reply TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    model TEXT NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    escalate INTEGER NOT NULL,
                    escalation_reason TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS order_outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    sync_status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    synced_at TEXT
                )
                """
            )

    def get_session(self, session_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT history_json, pending_items_json FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return [], []
        return json.loads(row["history_json"]), json.loads(row["pending_items_json"])

    def save_session(
        self,
        session_id: str,
        history: list[dict[str, Any]],
        pending_items: list[dict[str, Any]],
    ) -> None:
        trimmed_history = history[-10:]
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO chat_sessions (session_id, history_json, pending_items_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    history_json = excluded.history_json,
                    pending_items_json = excluded.pending_items_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    json.dumps(trimmed_history, ensure_ascii=False),
                    json.dumps(pending_items, ensure_ascii=False),
                    _utc_now(),
                ),
            )

    def log_chat(
        self,
        session_id: str,
        user_message: str,
        bot_reply: str,
        intent: str,
        model: str,
        latency_ms: int,
        escalate: bool,
        escalation_reason: str | None,
        pii_context: dict[str, Any] | None = None,
    ) -> int:
        masked_msg = mask_pii(user_message, pii_context)
        masked_reply = mask_pii(bot_reply, pii_context)
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO chat_logs (
                    session_id, user_message_masked, bot_reply, intent,
                    model, latency_ms, escalate, escalation_reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    masked_msg,
                    masked_reply,
                    intent,
                    model,
                    int(latency_ms),
                    1 if escalate else 0,
                    escalation_reason,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def enqueue_order(self, session_id: str, items: list[dict[str, Any]]) -> int:
        payload = {"session_id": session_id, "items": items}
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO order_outbox (session_id, payload_json, sync_status, attempts, created_at)
                VALUES (?, ?, 'pending', 0, ?)
                """,
                (session_id, json.dumps(payload, ensure_ascii=False), _utc_now()),
            )
            return int(cur.lastrowid)

    def mark_synced(self, outbox_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE order_outbox
                SET sync_status = 'synced', attempts = attempts + 1, last_error = NULL, synced_at = ?
                WHERE id = ?
                """,
                (_utc_now(), outbox_id),
            )

    def mark_failed(self, outbox_id: int, error: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE order_outbox
                SET sync_status = 'failed', attempts = attempts + 1, last_error = ?
                WHERE id = ?
                """,
                (error[:300], outbox_id),
            )

    def get_pending_orders(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, session_id, payload_json, sync_status, attempts, last_error, created_at
                FROM order_outbox
                WHERE sync_status IN ('pending', 'failed')
                ORDER BY id ASC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "session_id": r["session_id"],
                "payload": json.loads(r["payload_json"]),
                "sync_status": r["sync_status"],
                "attempts": int(r["attempts"]),
                "last_error": r["last_error"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def list_outbox(self, limit: int = 50) -> dict[str, Any]:
        with self._lock:
            counts_rows = self._conn.execute(
                "SELECT sync_status, COUNT(*) AS cnt FROM order_outbox GROUP BY sync_status"
            ).fetchall()
            log_count = int(self._conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0])
            session_count = int(self._conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0])
            rows = self._conn.execute(
                """
                SELECT id, session_id, payload_json, sync_status, attempts, last_error, created_at, synced_at
                FROM order_outbox
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        counts = {r["sync_status"]: int(r["cnt"]) for r in counts_rows}
        return {
            "chat_sessions": session_count,
            "chat_logs": log_count,
            "outbox_counts": {
                "pending": counts.get("pending", 0),
                "synced": counts.get("synced", 0),
                "failed": counts.get("failed", 0),
            },
            "orders": [
                {
                    "id": int(r["id"]),
                    "session_id": r["session_id"],
                    "payload": json.loads(r["payload_json"]),
                    "sync_status": r["sync_status"],
                    "attempts": int(r["attempts"]),
                    "last_error": r["last_error"],
                    "created_at": r["created_at"],
                    "synced_at": r["synced_at"],
                }
                for r in rows
            ],
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
