"""Pure standalone ML inference for the GO Saudagar Intent Classifier (Checklist D19).

Modul ini HANYA melakukan klasifikasi intent berbasis model ML:
    raw message -> preprocess_text() -> model.predict_proba() -> intent, confidence, probabilities

Tidak ada logika aplikasi (session state, pending_items, regex routing, override confidence).
Keputusan routing (template, RAG, ekstraksi, eskalasi, 9Router/LLM) adalah tanggung jawab AI service.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

import joblib

from src.preprocess import preprocess_text

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "intent_model.joblib"
_VALID_INTENTS: tuple[str, ...] = ("order", "faq", "escalation", "out_of_context", "greeting", "other")
_MAX_INPUT_CHARS = 2000
_DEFAULT_CONFIDENCE_THRESHOLD = 0.50

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, dict[str, Any]] = {}


@dataclass(frozen=True)
class IntentPrediction:
    intent: str
    confidence: float
    probabilities: dict[str, float]
    preprocessed_text: str
    is_low_confidence: bool
    confidence_threshold: float
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        """Kembalikan representasi dict yang siap diserialisasi ke JSON."""
        return asdict(self)


def _clear_intent_bundle_cache() -> None:
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()


def _verify_artifact_sha256(path: Path) -> None:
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


def _has_zero_known_features(model: Any, cleaned: str) -> bool:
    named_steps = getattr(model, "named_steps", None)
    if not isinstance(named_steps, dict) or "features" not in named_steps:
        return False
    features = named_steps["features"]
    X = features.transform([cleaned])
    if getattr(X, "nnz", 1) == 0:
        return True
    # Reject pure gibberish / unseen numeric / punctuation-only inputs that only match char_wb n-grams
    transformers = dict(getattr(features, "transformer_list", ()))
    word_vec = transformers.get("word_tfidf")
    if word_vec is not None and getattr(word_vec.transform([cleaned]), "nnz", 1) == 0:
        return True
    return False


def load_intent_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Muat bundle model (thread-safe, ter-cache, diverifikasi SHA-256 sebelum unpickle)."""
    key = str(Path(model_path).resolve())
    with _BUNDLE_LOCK:
        if key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Intent model artifact not found: {path.name}")
        _verify_artifact_sha256(path)
        bundle = joblib.load(path)
        _BUNDLE_CACHE[key] = bundle
        return bundle


load_intent_bundle.cache_clear = _clear_intent_bundle_cache  # type: ignore[attr-defined]


def predict_intent(
    message: str,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    confidence_threshold: float | None = None,
) -> IntentPrediction:
    """Prediksi intent murni dari model ML (tanpa override aturan aplikasi)."""
    bundle = load_intent_bundle(model_path)
    model = bundle["model"]
    version = str(bundle.get("model_version") or "unknown")
    thresholds = bundle.get("routing_thresholds") or {}
    th = float(
        confidence_threshold
        if confidence_threshold is not None
        else thresholds.get("route_specialist_threshold", _DEFAULT_CONFIDENCE_THRESHOLD)
    )

    raw_msg = message[:_MAX_INPUT_CHARS] if isinstance(message, str) else ""
    cleaned = preprocess_text(raw_msg)
    classes = [str(c) for c in model.classes_]

    if cleaned == "" or _has_zero_known_features(model, cleaned):
        return IntentPrediction(
            intent="other",
            confidence=0.0,
            probabilities={c: 0.0 for c in classes},
            preprocessed_text=cleaned,
            is_low_confidence=True,
            confidence_threshold=th,
            model_version=version,
        )

    probs_arr = model.predict_proba([cleaned])[0]
    probs = {c: round(float(p), 4) for c, p in zip(classes, probs_arr)}
    best_intent = max(probs, key=lambda k: probs[k])
    confidence = probs[best_intent]

    return IntentPrediction(
        intent=best_intent,
        confidence=confidence,
        probabilities=probs,
        preprocessed_text=cleaned,
        is_low_confidence=confidence < th,
        confidence_threshold=th,
        model_version=version,
    )


if __name__ == "__main__":
    sample_msg = " ".join(sys.argv[1:]).strip() or "Mau kirim kimchi 3 pcs 450rb ke Seoul"
    prediction = predict_intent(sample_msg)
    print(json.dumps(prediction.to_dict(), indent=2, ensure_ascii=False))
