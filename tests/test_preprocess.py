import pytest
from app.preprocess import normalize_text, mask_pii


@pytest.mark.parametrize(
    "raw,expected_fragment",
    [
        ("mau kirim brg ke korea", "barang"),
        ("no hp penerima +6281234561234", "+6281234561234"),
        ("almt tujuan Seoul Korea Selatan", "alamat tujuan"),
        ("pngrm Budi, pnrm Andi", "pengirim budi, penerima andi"),
    ],
)
def test_normalize_text_preserves_phone_and_expands_abbreviations(raw: str, expected_fragment: str):
    result = normalize_text(raw)
    assert expected_fragment in result.lower()


def test_mask_pii_removes_phone_numbers_for_logging():
    text = "Hubungi saya di +6281234561234 atau 081234567890"
    masked = mask_pii(text)
    assert "+6281234561234" not in masked
    assert "081234567890" not in masked
    assert "[PHONE]" in masked
