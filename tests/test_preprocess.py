import pytest
from app.preprocess import normalize_text, mask_pii, normalize_unit


@pytest.mark.parametrize(
    "raw,expected_fragment",
    [
        ("mau kirim kimchi 3 pcs kira2 450rb", "450000"),
        ("harga sekitar 1,5jt rupiah", "1500000"),
        ("estimasi Rp 450.000 per dus", "450000"),
        ("nilai 2.5 juta", "2500000"),
        ("kira2 harganya 100 rb", "100000"),
        ("mau kirim brg ke korea", "barang"),
    ],
)
def test_normalize_text_currencies_and_abbreviations(raw: str, expected_fragment: str):
    result = normalize_text(raw)
    assert expected_fragment in result.lower()


@pytest.mark.parametrize(
    "raw_unit,expected_unit",
    [
        ("pcs", "pcs"),
        ("biji", "pcs"),
        ("buah", "pcs"),
        ("kg", "kg"),
        ("kilo", "kg"),
        ("kilogram", "kg"),
        ("box", "box"),
        ("dus", "box"),
        ("kardus", "box"),
        ("kotak", "box"),
        ("pasang", "pasang"),
        ("psg", "pasang"),
        ("botol", "lainnya"),
    ],
)
def test_normalize_unit(raw_unit: str, expected_unit: str):
    assert normalize_unit(raw_unit) == expected_unit


def test_mask_pii_removes_phone_numbers():
    text = "Hubungi saya di +6281234561234 atau 081234567890"
    masked = mask_pii(text)
    assert "+6281234561234" not in masked
    assert "081234567890" not in masked
    assert "[PHONE]" in masked
