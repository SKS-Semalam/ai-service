"""Thread-safe in-memory telemetry and drift monitoring for GO Saudagar AI Service."""

from __future__ import annotations

from collections import Counter, deque
from datetime import datetime, timezone
import math
import threading
import time
from typing import Any

MAX_LATENCY_SAMPLES = 500
LOW_CONFIDENCE_THRESHOLD = 0.55


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    frac = rank - low
    return int(round(sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac))


class ServiceMetrics:
    """Thread-safe service metrics tracker for latency, intent routing, confidence drift, and errors."""

    def __init__(self, low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD) -> None:
        self._lock = threading.Lock()
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._start_mono = time.monotonic()
        self._low_conf_th = low_confidence_threshold

        self._requests_by_endpoint: Counter[str] = Counter()
        self._intent_counts: Counter[str] = Counter()
        self._route_action_counts: Counter[str] = Counter()
        self._risk_level_counts: Counter[str] = Counter()
        self._error_counts: Counter[str] = Counter()

        self._chat_total = 0
        self._bypass_total = 0
        self._llm_calls_total = 0
        self._llm_fallback_triggered_total = 0

        self._conf_total = 0
        self._conf_sum = 0.0
        self._low_conf_count = 0

        self._latencies: dict[str, deque[int]] = {
            "chat": deque(maxlen=MAX_LATENCY_SAMPLES),
            "predict_intent": deque(maxlen=MAX_LATENCY_SAMPLES),
            "predict_risk": deque(maxlen=MAX_LATENCY_SAMPLES),
            "extract": deque(maxlen=MAX_LATENCY_SAMPLES),
        }

    def _record_confidence(self, confidence: float | None) -> None:
        if confidence is None:
            return
        self._conf_total += 1
        self._conf_sum += float(confidence)
        if float(confidence) < self._low_conf_th:
            self._low_conf_count += 1

    def record_chat(
        self,
        intent: str,
        confidence: float | None,
        route_action: str | None,
        bypass_llm: bool,
        latency_ms: int,
        llm_called: bool,
        fallback_used: bool,
    ) -> None:
        with self._lock:
            self._requests_by_endpoint["chat"] += 1
            self._chat_total += 1
            self._intent_counts[intent] += 1
            if route_action:
                self._route_action_counts[route_action] += 1
            if bypass_llm:
                self._bypass_total += 1
            if llm_called:
                self._llm_calls_total += 1
            if fallback_used:
                self._llm_fallback_triggered_total += 1
            self._record_confidence(confidence)
            self._latencies["chat"].append(max(0, int(latency_ms)))

    def record_predict_intent(
        self,
        intent: str,
        confidence: float,
        route_action: str,
        latency_ms: int,
    ) -> None:
        with self._lock:
            self._requests_by_endpoint["predict_intent"] += 1
            self._intent_counts[intent] += 1
            self._route_action_counts[route_action] += 1
            self._record_confidence(confidence)
            self._latencies["predict_intent"].append(max(0, int(latency_ms)))

    def record_predict_risk(self, risk_level: str, latency_ms: int) -> None:
        with self._lock:
            self._requests_by_endpoint["predict_risk"] += 1
            self._risk_level_counts[risk_level] += 1
            self._latencies["predict_risk"].append(max(0, int(latency_ms)))

    def record_extract(self, latency_ms: int, fallback_used: bool = False) -> None:
        with self._lock:
            self._requests_by_endpoint["extract"] += 1
            self._llm_calls_total += 1
            if fallback_used:
                self._llm_fallback_triggered_total += 1
            self._latencies["extract"].append(max(0, int(latency_ms)))

    def record_error(self, status_code: int) -> None:
        with self._lock:
            self._error_counts[str(status_code)] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            bypass_rate = round((self._bypass_total / self._chat_total) * 100.0, 2) if self._chat_total else 0.0
            low_conf_rate = round((self._low_conf_count / self._conf_total) * 100.0, 2) if self._conf_total else 0.0
            mean_conf = round(self._conf_sum / self._conf_total, 4) if self._conf_total else 0.0

            latency_summary: dict[str, dict[str, int]] = {}
            for ep, samples in self._latencies.items():
                vals = sorted(samples)
                latency_summary[ep] = {
                    "count": len(vals),
                    "p50": _percentile(vals, 0.50),
                    "p95": _percentile(vals, 0.95),
                }

            return {
                "started_at": self._started_at,
                "uptime_seconds": round(time.monotonic() - self._start_mono, 2),
                "requests_by_endpoint": dict(self._requests_by_endpoint),
                "intent_counts": dict(self._intent_counts),
                "route_action_counts": dict(self._route_action_counts),
                "bypass_rate_pct": bypass_rate,
                "low_confidence_threshold": self._low_conf_th,
                "low_confidence_count": self._low_conf_count,
                "low_confidence_rate_pct": low_conf_rate,
                "mean_confidence": mean_conf,
                "llm_calls_total": self._llm_calls_total,
                "llm_fallback_triggered_total": self._llm_fallback_triggered_total,
                "risk_level_counts": dict(self._risk_level_counts),
                "error_counts": dict(self._error_counts),
                "latency_ms": latency_summary,
            }
