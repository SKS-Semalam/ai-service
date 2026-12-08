"""Golden parity tests ensuring ai-service preprocessing matches model_intent/src/preprocess.py."""

import pytest

from app.intent import predict_intent
from app.preprocess import mask_pii, normalize_text, preprocess_for_intent

GOLDEN_PREPROCESS_CASES: list[tuple[str, str]] = [
    ("+62 812 3456 7890", "<telp>"),
    ("0812-3456-7890", "<telp>"),
    ("+82 10 1234 5678", "<telp>"),
    ("010-1234-5678", "<telp>"),
    ("+60 12-345 6789", "<telp>"),
    ("budi@test.com", "<email>"),
    ("hubungi 08123456\n2 pcs baju", "hubungi 08123456 2 pcs baju"),
    ("hubungi 0812345678\n2 pcs baju", "hubungi <telp> 2 pcs baju"),
    ("resi 120812345678", "resi 120812345678"),
    ("resi jp 08123456789", "resi jp resi dummy"),
    ("3 bijiii", "3 pcs"),
    ("450rbbb", "450000"),
    ("1,500rb", "1500000"),
    ("1.500.000rb", "1500000000"),
    ("2kilo", "2 kg"),
    ("berat 500 g kopi", "berat 500 g kopi"),
    ("\uff48\uff41\uff4c\uff4f", "halo"),
    ("assalamu\u200balaikum", "assalamualaikum"),
    ("rp 5000", "5000"),
    ("", ""),
]


@pytest.mark.parametrize("raw,expected", GOLDEN_PREPROCESS_CASES)
def test_preprocess_for_intent_golden_parity(raw: str, expected: str) -> None:
    assert preprocess_for_intent(raw) == expected


def test_preprocess_overflow_truncation_and_null_safety() -> None:
    extreme = "harga " + ("9" * 400) + "rb"
    out = preprocess_for_intent(extreme)
    assert isinstance(out, str) and out.startswith("harga ")

    long_text = ("halo " * 500) + "ekstremtail"
    truncated = preprocess_for_intent(long_text)
    assert len(truncated) <= 2000
    assert "ekstremtail" not in truncated

    assert preprocess_for_intent(None) == ""  # type: ignore[arg-type]
    assert mask_pii(None) == ""  # type: ignore[arg-type]
    assert normalize_text(None) == ""  # type: ignore[arg-type]


def test_normalize_text_preserves_phone_and_mask_pii_covers_intl_and_email() -> None:
    raw = "Kontak +821012345678 atau +62 812 3456 7890 dan budi@test.com serta 010-1234-5678"
    assert "+821012345678" in normalize_text(raw)

    masked = mask_pii(raw)
    assert "+821012345678" not in masked
    assert "+62 812 3456 7890" not in masked
    assert "budi@test.com" not in masked
    assert "010-1234-5678" not in masked
    assert "[PHONE]" in masked
    assert "[EMAIL]" in masked


def test_state_guard_uses_order_probability_not_greeting() -> None:
    pred = predict_intent("Halo min", pending_items=[{"nama_barang": "Kimchi"}])
    assert pred is not None
    assert pred.intent == "order"
    assert pred.route_action == "extract_llm"
    assert pred.bypass_llm is False
    assert pred.confidence == pred.probabilities["order"]


def test_empty_input_routes_to_other_fallback() -> None:
    pred = predict_intent("   ")
    assert pred is not None
    assert pred.intent == "other"
    assert pred.confidence == 0.0
    assert pred.route_action == "llm_fallback"
    assert pred.bypass_llm is False
