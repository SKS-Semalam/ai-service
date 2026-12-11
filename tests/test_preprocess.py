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


def test_mask_pii_hides_kr_my_phones_email_pccc_and_entities():
    raw = (
        "Pengirim Budi Santoso di Jl. Sudirman No 10, email budi@example.com, "
        "penerima Kim Minho di Gangnam-gu Seoul no +821012345678 PCCC P230005391411 "
        "atau cadangan Malaysia +60123456789"
    )
    masked = mask_pii(
        raw,
        {
            "nama_pengirim": "Budi Santoso",
            "alamat_pengirim": "Jl. Sudirman No 10",
            "nama_penerima": "Kim Minho",
            "alamat_tujuan": "Gangnam-gu Seoul",
        },
    )
    for sensitive in (
        "Budi Santoso",
        "Jl. Sudirman No 10",
        "budi@example.com",
        "Kim Minho",
        "Gangnam-gu Seoul",
        "+821012345678",
        "P230005391411",
        "+60123456789",
    ):
        assert sensitive not in masked
    assert "[SENDER_NAME]" in masked
    assert "[SENDER_ADDRESS]" in masked
    assert "[CONSIGNEE_NAME]" in masked
    assert "[CONSIGNEE_ADDRESS]" in masked
    assert "[EMAIL]" in masked
    assert "[PCCC]" in masked
    assert "[PHONE]" in masked
