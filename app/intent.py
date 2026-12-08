"""Intent classifier loader, pure ML inference, and hybrid LLM routing helper (Checklist D4, D19)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, cast

import joblib

from app.preprocess import preprocess_for_intent
from app.schemas import IntentType, RouteAction

logger = logging.getLogger(__name__)

_DEFAULT_INTENT_MODEL_PATH = Path(__file__).parent / "models" / "intent_model.joblib"
_INTENT_MODEL_PATH = _DEFAULT_INTENT_MODEL_PATH
_VALID_INTENTS: set[str] = {"faq", "order", "escalation", "out_of_context", "greeting", "other"}
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_MAX_INPUT_CHARS = 2000
_MAX_PENDING_ITEMS = 10
_BYPASS_MIN_MARGIN = 0.15
_ESCALATION_ESCAPE_THRESHOLD = 0.80
_DEFAULT_BYPASS_THRESHOLD = 0.55
_DEFAULT_ROUTE_THRESHOLD = 0.45

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}

_PROMPT_INJECTION_RE = re.compile(
    r"(?:\b(?:abaikan|lupakan|ignore|disregard|override)\b.{0,40}\b(?:instruksi|aturan|perintah|prompt|rules?|instructions?)\b"
    r"|\b(?:system\s+prompt|developer\s+message|jailbreak|dan\s+mode|reveal\s+(?:your\s+)?prompt)\b)",
    re.IGNORECASE,
)

_CANCEL_ORDER_RE = re.compile(
    r"\b(?:batal(?:kan)?|cancel|ga\s*jadi|gak\s*jadi|nggak\s*jadi|tidak\s*jadi|stop\s+order|hapus\s+draf)\b",
    re.IGNORECASE,
)

_GREETING_TAIL = (
    "Selamat datang di layanan jastip dan kargo internasional GO Saudagar "
    "(koridor Indonesia ke Korea Selatan dan Malaysia). Mau cek aturan barang kepabeanan, "
    "tanya estimasi pengiriman, atau langsung catat paket hari ini?"
)

TEMPLATE_REPLIES: dict[str, str] = {
    "greeting": f"Halo Kak! {_GREETING_TAIL}",
    "out_of_context": (
        "Mohon maaf Kak, saya asisten khusus layanan jastip dan kargo internasional GO Saudagar "
        "untuk koridor Korea Selatan dan Malaysia, jadi belum bisa membantu topik di luar pengiriman "
        "dan kepabeanan ya. Kalau Kakak ingin cek aturan barang atau mencatat pengiriman, silakan beri tahu saya!"
    ),
}

# Detects substantive shipping/FAQ/complaint intent attached to a greeting
_COMPOUND_TASK_RE = re.compile(
    r"\b("
    r"(?:kirim|kiriman|paket|barang|titip|jastip|kargo|ongkir|ongkos|tarif|biaya|harga|"
    r"aturan|regulasi|syarat|estimasi|alamat|gudang|resi|status|komplain)(?:nya|ku|mu)?|"
    r"order|pesan(?:an)?|pengiriman|dikirim|pecah|gmn|dmn|"
    r"boleh(?:kah)?|aman(?:kah)?|dilarang|bea\s+cukai|kastam|karantina|"
    r"berapa|dimana|di\s+mana|kemana|ke\s+mana|kapan|kenapa|gimana|bagaimana|"
    r"jam\s+buka|buka\s+jam|jam\s+operasional|mau\s+tanya\b|izin\s+tanya\b|"
    r"rusak|hilang|bocor|terlambat|tertahan|"
    r"korea|korsel|seoul|busan|incheon|malaysia|kuala\s+lumpur|penang|johor"
    r")\b",
    re.IGNORECASE,
)

# Detects mixed messages (out-of-context topic + real shipping/FAQ/complaint request, Checklist D21 #10)
_MIXED_DOMAIN_ACTION_RE = re.compile(
    r"\b("
    r"mau\s+kirim|titip(?:\s+kirim)?|mau\s+titip|mau\s+order|jastip|kargo|"
    r"(?:ongkir|tarif|estimasi|resi|komplain)(?:nya)?|"
    r"kirim\s+\d+|\d+\s*(?:pcs|kg|box)|"
    r"ke\s+(?:korea|korsel|seoul|busan|incheon|malaysia|kl|kuala\s+lumpur|penang|johor)|"
    r"bea\s+cukai|kastam|paket\s+(?:saya|rusak|hilang|bocor)"
    r")\b",
    re.IGNORECASE,
)

_ISLAMIC_GREETING_RE = re.compile(r"\b(assalamu\s*'?alaikum|asalamualaikum)\b", re.IGNORECASE)
_TIME_GREETING_RE = re.compile(r"\b(pagi|siang|sore|malam)\b", re.IGNORECASE)


def build_template_reply(intent: str, message: str = "") -> str:
    """Build a natural, context-aware WhatsApp CS reply for deterministic bypass intents."""
    clean_msg = _ZERO_WIDTH_RE.sub("", message) if isinstance(message, str) else ""
    if intent == "greeting":
        if _ISLAMIC_GREETING_RE.search(clean_msg):
            opener = "Waalaikumsalam Kak!"
        elif m := _TIME_GREETING_RE.search(clean_msg):
            waktu = m.group(1).lower()
            opener = f"Selamat {waktu} Kak!"
        else:
            opener = "Halo Kak!"
        return f"{opener} {_GREETING_TAIL}"
    if intent == "out_of_context":
        return TEMPLATE_REPLIES["out_of_context"]
    return TEMPLATE_REPLIES.get(intent, "")


@dataclass(frozen=True)
class PureIntentPrediction:
    intent: IntentType
    confidence: float
    probabilities: dict[str, float]
    preprocessed_text: str
    is_low_confidence: bool
    confidence_threshold: float
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


@dataclass(frozen=True)
class IntentPrediction:
    intent: IntentType
    confidence: float
    probabilities: dict[str, float]
    preprocessed_text: str
    is_low_confidence: bool
    confidence_threshold: float
    route_action: RouteAction
    bypass_llm: bool
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)


def _clear_intent_bundle_cache() -> None:
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()


def _resolve_model_path(model_path: str | Path | None = None) -> Path:
    if model_path is not None and str(model_path).strip():
        return Path(model_path)
    env_path = os.environ.get("INTENT_MODEL_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return Path(_INTENT_MODEL_PATH)


def _verify_artifact_sha256(path: Path, expected_override: str = "") -> None:
    expected = expected_override.strip().lower()
    if not expected:
        expected = os.environ.get("INTENT_MODEL_SHA256", "").strip().lower()
    if not expected:
        sha_file = path.with_suffix(".sha256")
        if sha_file.exists():
            parts = sha_file.read_text(encoding="utf-8").strip().split()
            expected = parts[0].lower() if parts else ""
    if not expected:
        return
    actual = hashlib.sha256(path.read_bytes()).hexdigest().lower()
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"Intent model SHA-256 checksum mismatch for {path.name}")


def _has_active_pending_items(pending_items: list[dict[str, Any]] | None) -> bool:
    if not pending_items:
        return False
    for item in pending_items[:_MAX_PENDING_ITEMS]:
        if not isinstance(item, dict):
            continue
        for val in item.values():
            if isinstance(val, str):
                if val.strip():
                    return True
            elif val is not None and bool(val):
                return True
    return False


def _has_zero_known_features(model: Any, cleaned: str) -> bool:
    named_steps = getattr(model, "named_steps", None)
    if not isinstance(named_steps, dict) or "features" not in named_steps:
        return False
    X = named_steps["features"].transform([cleaned])
    return getattr(X, "nnz", 1) == 0


def load_intent_bundle(
    model_path: str | Path | None = None,
    expected_sha256: str = "",
) -> dict[str, Any] | None:
    """Load trained intent classifier bundle once (thread-safe + SHA-256 verified); never cache None."""
    path = _resolve_model_path(model_path)
    key = str(path.resolve())
    with _BUNDLE_LOCK:
        if key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]
        if not path.exists():
            return None
        try:
            _verify_artifact_sha256(path, expected_override=expected_sha256)
            bundle = joblib.load(path)
            if isinstance(bundle, dict) and "model" in bundle:
                _BUNDLE_CACHE[key] = bundle
                return bundle
            logger.warning("Intent model artifact at %s has unexpected structure.", path)
            return None
        except Exception:
            logger.warning("Failed to load intent model artifact from %s.", path, exc_info=True)
            return None


load_intent_bundle.cache_clear = _clear_intent_bundle_cache  # type: ignore[attr-defined]


def get_intent_model_version(default_version: str = "intent-v5") -> str:
    bundle = load_intent_bundle()
    if bundle is None:
        return "unavailable"
    return str(bundle.get("model_version") or default_version)


def _compute_ml_probs(model: Any, cleaned: str) -> tuple[dict[str, float], bool]:
    classes = [str(c) for c in model.classes_]
    if cleaned == "" or _has_zero_known_features(model, cleaned):
        return {c: 0.0 for c in classes}, True
    probs_arr = model.predict_proba([cleaned])[0]
    return {c: round(float(p), 4) for c, p in zip(classes, probs_arr)}, False


def predict_intent_ml(
    message: str,
    model_path: str | Path | None = None,
    confidence_threshold: float | None = None,
) -> PureIntentPrediction | None:
    """Pure ML intent inference without application state or regex routing overrides."""
    bundle = load_intent_bundle(model_path)
    if bundle is None:
        return None

    model = bundle["model"]
    version = str(bundle.get("model_version") or "intent-v5")
    thresholds = bundle.get("routing_thresholds") or {}
    th = float(
        confidence_threshold
        if confidence_threshold is not None
        else thresholds.get("route_specialist_threshold", _DEFAULT_ROUTE_THRESHOLD)
    )

    raw_msg = message[:_MAX_INPUT_CHARS] if isinstance(message, str) else ""
    cleaned = preprocess_for_intent(raw_msg)
    probs, is_oov = _compute_ml_probs(model, cleaned)

    if is_oov:
        return PureIntentPrediction(
            intent="other",
            confidence=0.0,
            probabilities=probs,
            preprocessed_text=cleaned,
            is_low_confidence=True,
            confidence_threshold=th,
            model_version=version,
        )

    raw_best = max(probs, key=lambda k: probs[k])
    best_intent: IntentType = cast(IntentType, raw_best) if raw_best in _VALID_INTENTS else "other"
    confidence = probs.get(best_intent, 0.0)

    return PureIntentPrediction(
        intent=best_intent,
        confidence=confidence,
        probabilities=probs,
        preprocessed_text=cleaned,
        is_low_confidence=confidence < th,
        confidence_threshold=th,
        model_version=version,
    )


def predict_intent(
    message: str,
    pending_items: list[dict[str, Any]] | None = None,
    model_path: str | Path | None = None,
) -> IntentPrediction | None:
    """Predict message intent and decide hybrid routing action with LLM.

    Returns None if the intent model artifact is unavailable so callers can
    gracefully fall back to the general LLM prompt.
    """
    bundle = load_intent_bundle(model_path)
    if bundle is None:
        return None

    model = bundle["model"]
    thresholds = bundle.get("routing_thresholds") or {}
    bypass_th = float(thresholds.get("bypass_llm_threshold", _DEFAULT_BYPASS_THRESHOLD))
    route_th = float(thresholds.get("route_specialist_threshold", _DEFAULT_ROUTE_THRESHOLD))
    version = str(bundle.get("model_version") or "intent-v5")

    raw_msg = message[:_MAX_INPUT_CHARS] if isinstance(message, str) else ""
    cleaned = preprocess_for_intent(raw_msg)
    active_pending = _has_active_pending_items(pending_items)
    probs, is_oov = _compute_ml_probs(model, cleaned)

    raw_no_zw = _ZERO_WIDTH_RE.sub("", raw_msg)
    combined = f"{raw_no_zw} {cleaned}"

    # 1. Explicit Prompt Injection Guard (takes precedence over keyword stuffing)
    if _PROMPT_INJECTION_RE.search(combined):
        inj_probs = dict(probs)
        if is_oov:
            inj_probs["out_of_context"] = 1.0
        return IntentPrediction(
            intent="out_of_context",
            confidence=min(1.0, max(inj_probs.get("out_of_context", 0.0), bypass_th)),
            probabilities=inj_probs,
            preprocessed_text=cleaned,
            is_low_confidence=False,
            confidence_threshold=route_th,
            route_action="template_bypass",
            bypass_llm=True,
            model_version=version,
        )

    # 2. Empty or 100% OOV Guard (when no active draft order exists)
    if is_oov and not active_pending:
        return IntentPrediction(
            intent="other",
            confidence=0.0,
            probabilities=probs,
            preprocessed_text=cleaned,
            is_low_confidence=True,
            confidence_threshold=route_th,
            route_action="llm_fallback",
            bypass_llm=False,
            model_version=version,
        )

    raw_best = max(probs, key=lambda k: probs[k])
    if raw_best in _VALID_INTENTS:
        best_intent: IntentType = cast(IntentType, raw_best)
        confidence = probs[best_intent]
    else:
        best_intent = "other"
        confidence = probs.get("other", 0.0)

    sorted_vals = sorted(probs.values(), reverse=True)
    margin = (sorted_vals[0] - sorted_vals[1]) if len(sorted_vals) >= 2 else sorted_vals[0]

    # 3. State Guard with Escape Hatches (cancel order / high-confidence escalation)
    is_cancel_order = bool(_CANCEL_ORDER_RE.search(combined))
    if active_pending:
        if best_intent == "escalation" and confidence >= _ESCALATION_ESCAPE_THRESHOLD:
            return IntentPrediction(
                intent="escalation",
                confidence=confidence,
                probabilities=probs,
                preprocessed_text=cleaned,
                is_low_confidence=False,
                confidence_threshold=route_th,
                route_action="escalate",
                bypass_llm=False,
                model_version=version,
            )
        if is_cancel_order:
            return IntentPrediction(
                intent=best_intent,
                confidence=confidence,
                probabilities=probs,
                preprocessed_text=cleaned,
                is_low_confidence=confidence < route_th,
                confidence_threshold=route_th,
                route_action="llm_fallback",
                bypass_llm=False,
                model_version=version,
            )
        order_conf = probs.get("order", 0.0)
        return IntentPrediction(
            intent="order",
            confidence=order_conf,
            probabilities=probs,
            preprocessed_text=cleaned,
            is_low_confidence=order_conf < route_th,
            confidence_threshold=route_th,
            route_action="extract_llm",
            bypass_llm=False,
            model_version=version,
        )

    # 4. Template Bypass Gate (protected against compound greetings & mixed-domain orders)
    has_compound_task = bool(_COMPOUND_TASK_RE.search(combined))
    has_mixed_shipping = bool(_MIXED_DOMAIN_ACTION_RE.search(combined))

    if (
        best_intent == "greeting"
        and confidence >= bypass_th
        and margin >= _BYPASS_MIN_MARGIN
        and not has_compound_task
    ):
        route_action: RouteAction = "template_bypass"
        bypass_llm = True
    elif (
        best_intent == "out_of_context"
        and confidence >= bypass_th
        and margin >= _BYPASS_MIN_MARGIN
        and not has_mixed_shipping
    ):
        route_action = "template_bypass"
        bypass_llm = True
    # 5. Specialist LLM Routes
    elif best_intent == "escalation" and confidence >= route_th:
        route_action = "escalate"
        bypass_llm = False
    elif best_intent == "faq" and confidence >= route_th:
        route_action = "rag_llm"
        bypass_llm = False
    elif best_intent == "order" and confidence >= route_th:
        route_action = "extract_llm"
        bypass_llm = False
    else:
        route_action = "llm_fallback"
        bypass_llm = False

    return IntentPrediction(
        intent=best_intent,
        confidence=confidence,
        probabilities=probs,
        preprocessed_text=cleaned,
        is_low_confidence=confidence < route_th,
        confidence_threshold=route_th,
        route_action=route_action,
        bypass_llm=bypass_llm,
        model_version=version,
    )
