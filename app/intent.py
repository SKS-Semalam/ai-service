from functools import lru_cache
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import unicodedata

import joblib

_MODELS_DIR = Path(__file__).parent / "models"
_INTENT_MODEL_PATH = _MODELS_DIR / "intent_model.joblib"
_INTENT_SHA_PATH = _MODELS_DIR / "intent_model.sha256"
_INTENT_METRICS_PATH = _MODELS_DIR / "intent_metrics.json"

_MAX_INPUT_CHARS = 2000
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_STIF_DUMMY_RESI_RE = re.compile(r"\b(jp|jd|jb)\s+08123456789\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+|00)?62[ \t-]?8|08)\d(?:[\d \t-]{6,12}\d)(?!\d)"
    r"|(?<!\d)(?:\+82[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
    r"|(?<!\d)(?:\+60[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
)
_RP_THOUSAND_RE = re.compile(r"\brp\.?\s*(\d{1,3}(?:\.\d{3})+)\b", re.IGNORECASE)
_RP_PLAIN_RE = re.compile(r"\brp\.?\s*(\d{4,12})\b", re.IGNORECASE)
_MONEY_UNIT_RE = re.compile(
    r"\b(?:rp\.?\s*)?(\d{1,3}(?:[.,]\d{3})+|\d{1,12}(?:[.,]\d{1,2})?)\s*(rb|ribu|jt|juta)\b",
    re.IGNORECASE,
)
_THOUSAND_GROUP_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_REPEAT_CHAR_RE = re.compile(r"([a-z])\1{2,}")
_DIGIT_ALPHA_RE = re.compile(r"(\d)([a-z])")
_PUNCT_SPACE_RE = re.compile(r"\s*([?!])\s*")

_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(biji|buah|pc)\b"), "pcs"),
    (re.compile(r"\b(kilo|kilogram|kgs)\b"), "kg"),
    (re.compile(r"\b(pak|pack|dus|kardus|kotak)\b"), "box"),
)

_SLANG_DICT: dict[str, str] = {
    "kira2": "kira-kira", "brg": "barang", "bbrp": "beberapa", "almt": "alamat",
    "pngrm": "pengirim", "pnrm": "penerima", "yg": "yang", "tdk": "tidak",
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "gk": "tidak",
    "bisa2": "bisa-bisa", "udh": "sudah", "udah": "sudah", "sdh": "sudah",
    "blm": "belum", "kmrn": "kemarin", "skrg": "sekarang", "knp": "kenapa",
    "kpn": "kapan", "brp": "berapa", "krm": "kirim", "trims": "terima kasih",
    "min": "admin", "koq": "kok", "kog": "kok", "sampe": "sampai",
    "nyampe": "sampai", "msk": "masuk", "otw": "dalam perjalanan",
}


def _normalize_money_match(match: re.Match[str]) -> str:
    raw_num = match.group(1)
    multiplier = 1_000 if match.group(2).lower() in ("rb", "ribu") else 1_000_000
    try:
        if _THOUSAND_GROUP_RE.match(raw_num):
            num = float(raw_num.replace(".", "").replace(",", ""))
        else:
            num = float(raw_num.replace(",", "."))
        val = num * multiplier
        if not math.isfinite(val) or val > 10**15:
            return match.group(0)
        return str(int(round(val)))
    except (ValueError, OverflowError):
        return match.group(0)


def preprocess_intent_text(text: str) -> str:
    """Train/serve parity preprocessing matching model_intent/src/preprocess.py (intent-v2)."""
    if not isinstance(text, str):
        return ""
    out = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text[:_MAX_INPUT_CHARS]))
    out = _STIF_DUMMY_RESI_RE.sub(r"\1 resi_dummy", out)
    out = _EMAIL_RE.sub("<EMAIL>", out)
    out = _PHONE_RE.sub("<TELP>", out).lower()
    out = _REPEAT_CHAR_RE.sub(r"\1", out)
    out = _MONEY_UNIT_RE.sub(_normalize_money_match, out)
    out = _RP_THOUSAND_RE.sub(lambda m: m.group(1).replace(".", ""), out)
    out = _RP_PLAIN_RE.sub(lambda m: m.group(1), out)
    out = _DIGIT_ALPHA_RE.sub(r"\1 \2", out)
    for pattern, repl in _UNIT_PATTERNS:
        out = pattern.sub(repl, out)
    out = _PUNCT_SPACE_RE.sub(r" \1 ", out)
    out = re.sub(r"[^a-z0-9<>?!\-\s]", " ", out)
    tokens = [_SLANG_DICT.get(tok, tok) for tok in out.split()]
    return re.sub(r"\s+", " ", " ".join(tokens)).strip()


def _verify_sha256(path: Path) -> None:
    if not _INTENT_SHA_PATH.exists():
        return
    parts = _INTENT_SHA_PATH.read_text(encoding="utf-8").strip().split()
    expected = parts[0].lower() if parts else ""
    if not expected:
        return
    actual = hashlib.sha256(path.read_bytes()).hexdigest().lower()
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"Intent model SHA-256 checksum mismatch for {path.name}")


@lru_cache(maxsize=1)
def load_intent_model():
    """Load trained intent classification bundle/pipeline once at startup."""
    if not _INTENT_MODEL_PATH.exists():
        return None
    _verify_sha256(_INTENT_MODEL_PATH)
    return joblib.load(_INTENT_MODEL_PATH)


@lru_cache(maxsize=1)
def get_intent_model_version(default_version: str = "intent-v2") -> str:
    loaded = load_intent_model()
    if isinstance(loaded, dict) and loaded.get("model_version"):
        return str(loaded["model_version"])
    if _INTENT_METRICS_PATH.exists():
        try:
            meta = json.loads(_INTENT_METRICS_PATH.read_text(encoding="utf-8"))
            return str(meta.get("model_version") or default_version)
        except Exception:
            pass
    return default_version


def get_intent_thresholds() -> tuple[float, float]:
    """Return (bypass_llm_threshold, route_specialist_threshold) from bundle or defaults."""
    loaded = load_intent_model()
    if isinstance(loaded, dict):
        th = loaded.get("routing_thresholds") or {}
        return float(th.get("bypass_llm_threshold", 0.60)), float(th.get("route_specialist_threshold", 0.45))
    return 0.60, 0.45


def predict_intent(text: str) -> tuple[str, float, str]:
    """Return (intent, confidence, model_version) for a preprocessed customer message."""
    loaded = load_intent_model()
    if loaded is None:
        return "other", 0.0, "unavailable"

    model = loaded["model"] if isinstance(loaded, dict) else loaded
    cleaned = preprocess_intent_text(text)
    if not cleaned:
        return "other", 0.0, get_intent_model_version()

    named_steps = getattr(model, "named_steps", None)
    if isinstance(named_steps, dict) and "features" in named_steps:
        features = named_steps["features"]
        if getattr(features.transform([cleaned]), "nnz", 1) == 0:
            return "other", 0.0, get_intent_model_version()
        transformers = dict(getattr(features, "transformer_list", ()))
        word_vec = transformers.get("word_tfidf")
        if word_vec is not None and getattr(word_vec.transform([cleaned]), "nnz", 1) == 0:
            return "other", 0.0, get_intent_model_version()

    probs = model.predict_proba([cleaned])[0]
    best_idx = int(probs.argmax())
    return str(model.classes_[best_idx]), round(float(probs[best_idx]), 4), get_intent_model_version()
