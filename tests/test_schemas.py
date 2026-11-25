import pytest
from pydantic import ValidationError
from app.schemas import ChatRequest, ChatMessage, ItemExtracted, ItemDraft, PredictRiskRequest, PredictRiskResponse


def test_item_extracted_valid():
    item = ItemExtracted(
        nama_barang="Kimchi 1kg",
        kategori="Makanan",
        jumlah=3,
        satuan="pcs",
        estimasi_nilai=450000,
    )
    assert item.estimasi_nilai == 450000


@pytest.mark.parametrize(
    "kwargs",
    [
        {"nama_barang": "A", "kategori": "Makanan", "jumlah": 1, "satuan": "pcs", "estimasi_nilai": 1000},
        {"nama_barang": "Kimchi", "kategori": "M", "jumlah": 1, "satuan": "pcs", "estimasi_nilai": 1000},
        {"nama_barang": "Kimchi", "kategori": "Makanan", "jumlah": 0, "satuan": "pcs", "estimasi_nilai": 1000},
        {"nama_barang": "Kimchi", "kategori": "Makanan", "jumlah": 1, "satuan": "karung", "estimasi_nilai": 1000},
        {"nama_barang": "Kimchi", "kategori": "Makanan", "jumlah": 1, "satuan": "pcs", "estimasi_nilai": -100},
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
