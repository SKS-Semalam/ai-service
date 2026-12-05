import pytest
from app.risk import load_risk_model, predict_item_risk
from app.schemas import PredictRiskRequest


def test_trained_model_artifact_loads():
    model = load_risk_model()
    assert model is not None


@pytest.mark.parametrize(
    "nama_barang,kategori,negara",
    [
        ("Baterai lithium cair", "Elektronik", "KR"),
        ("Senjata tajam pisau lipat", "Senjata & Tajam", "MY"),
        ("Obat terlarang ganja", "Obat & Suplemen", "KR"),
        ("Aerosol semprotan anti nyamuk", "Kimia & Cairan", "MY"),
    ],
)
def test_mandatory_dangerous_goods_prd_ml5(nama_barang: str, kategori: str, negara: str):
    req = PredictRiskRequest(nama_barang=nama_barang, kategori=kategori, negara_tujuan=negara)
    res = predict_item_risk(req)
    assert res.risk_level == "high"
    assert res.is_dangerous is True
    assert res.risk_score >= 0.7


@pytest.mark.parametrize(
    "nama_barang,kategori,negara",
    [
        ("Baju batik lengan panjang", "Pakaian", "KR"),
        ("Kabel data USB-C tanpa baterai", "Elektronik", "MY"),
        ("Keripik singkong kemasan pabrik", "Makanan", "KR"),
    ],
)
def test_safe_goods_predict_low_risk(nama_barang: str, kategori: str, negara: str):
    req = PredictRiskRequest(nama_barang=nama_barang, kategori=kategori, negara_tujuan=negara)
    res = predict_item_risk(req)
    assert res.risk_level == "low"
    assert res.is_dangerous is False
    assert res.risk_score < 0.4


def test_ds_hybrid_rich_features_and_guardrails():
    # 1. Rendang sapi ID -> KR = PROHIBITED
    res_rendang = predict_item_risk(
        PredictRiskRequest(
            nama_barang="rendang sapi",
            kategori="makanan_minuman",
            arah_pengiriman="ID_KR",
            jumlah=3,
            mengandung_daging="ya_sapi",
            jenis_kemasan="pabrikan_berlabel",
            total_berat_pangan_order_kg=0.75,
        )
    )
    assert res_rendang.ds_label == "PROHIBITED"
    assert res_rendang.risk_level == "high"
    assert res_rendang.is_dangerous is True

    # 2. Kosmetik >20 pcs KR -> ID = RESTRICTED (guardrail)
    res_serum = predict_item_risk(
        PredictRiskRequest(
            nama_barang="serum korea",
            kategori="kosmetik_perawatan",
            arah_pengiriman="KR_ID",
            jumlah=30,
            izin_edar="ya",
            segmen_pelanggan="reseller",
            total_pcs_kosmetik_order=30,
            tier_merek="premium",
        )
    )
    assert res_serum.ds_label == "RESTRICTED"
    assert res_serum.risk_level == "medium"
    assert res_serum.guardrail_triggered == "RESTRICTED"

    # 3. Parfum via pos_ems = PROHIBITED
    res_parfum_ems = predict_item_risk(
        PredictRiskRequest(
            nama_barang="parfum",
            kategori="kosmetik_perawatan",
            arah_pengiriman="ID_KR",
            channel="pos_ems",
            jumlah=1,
            bentuk_barang="cair",
            volume_total_ml=50,
            tier_merek="premium",
        )
    )
    assert res_parfum_ems.ds_label == "PROHIBITED"
    assert res_parfum_ems.risk_level == "high"

    # 4. Baterai > 100 Wh = PROHIBITED (guardrail)
    res_batt = predict_item_risk(
        PredictRiskRequest(
            nama_barang="baterai portable",
            kategori="elektronik",
            arah_pengiriman="ID_KR",
            kapasitas_baterai_wh=150,
        )
    )
    assert res_batt.ds_label == "PROHIBITED"
    assert res_batt.guardrail_triggered == "PROHIBITED"
