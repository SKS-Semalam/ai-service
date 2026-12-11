import pytest
from pydantic import ValidationError
from app.schemas import ChatRequest, ChatMessage, ItemExtracted, PredictRiskRequest, PredictRiskResponse


def test_item_extracted_valid():
    item = ItemExtracted(
        nama_barang="Kimchi 1kg",
        kategori="Makanan",
        jumlah=1,
        satuan="kg",
        estimasi_nilai=250000,
        negara_tujuan="KR",
        nama_pengirim="Budi Santoso",
        alamat_pengirim="Jl. Sudirman No. 10, Jakarta Selatan",
        nama_penerima="Kim Min-jun",
        alamat_tujuan="Gangnam-gu, Seoul, South Korea",
        no_telp_penerima="+821012345678",
    )
    assert item.nama_barang == "Kimchi 1kg"
    assert item.no_telp_penerima == "+821012345678"
    assert item.berat_kg is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "nama_barang": "A",
            "nama_pengirim": "Budi",
            "alamat_pengirim": "Jakarta",
            "nama_penerima": "Andi",
            "alamat_tujuan": "Seoul",
            "no_telp_penerima": "+821012345678",
        },
        {
            "nama_barang": "Kimchi",
            "nama_pengirim": "B",
            "alamat_pengirim": "Jakarta",
            "nama_penerima": "Andi",
            "alamat_tujuan": "Seoul",
            "no_telp_penerima": "+821012345678",
        },
        {
            "nama_barang": "Kimchi",
            "nama_pengirim": "Budi",
            "alamat_pengirim": "Jkt",
            "nama_penerima": "Andi",
            "alamat_tujuan": "Seoul",
            "no_telp_penerima": "+821012345678",
        },
        {
            "nama_barang": "Kimchi",
            "nama_pengirim": "Budi",
            "alamat_pengirim": "Jakarta",
            "nama_penerima": "Andi",
            "alamat_tujuan": "Seoul",
            "no_telp_penerima": "123",
        },
        {
            "nama_barang": "Kimchi",
            "nama_pengirim": "Budi",
            "alamat_pengirim": "Jakarta",
            "nama_penerima": "Andi",
            "alamat_tujuan": "Seoul",
            "no_telp_penerima": "bukan-nomor-telp",
        },
    ],
)
def test_item_extracted_invalid_fields(kwargs):
    with pytest.raises(ValidationError):
        ItemExtracted(**kwargs)


def test_chat_request_rejects_long_message_and_extra_fields():
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="x" * 2001)

    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="halo", unknown_field="forbidden")


def test_chat_request_rejects_over_10_history_turns():
    history = [ChatMessage(role="user", content="hi") for _ in range(11)]
    with pytest.raises(ValidationError):
        ChatRequest(session_id="s1", message="halo", history=history)


def test_predict_risk_schema():
    req = PredictRiskRequest(nama_barang="Power bank lithium", kategori="Elektronik", negara_tujuan="KR")
    assert req.negara_tujuan == "KR"

    resp = PredictRiskResponse(
        risk_level="high",
        risk_score=0.92,
        is_dangerous=True,
        reason="Baterai lithium: pembatasan pengiriman udara.",
        model_version="rf-v1",
    )
    assert resp.is_dangerous is True
