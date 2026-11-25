from app.schemas import PredictRiskRequest, PredictRiskResponse

_HIGH_RISK = (
    "baterai lithium", "lithium", "power bank", "powerbank", "aki",
    "aerosol", "senjata", "pisau", "narkotika", "obat terlarang",
    "bahan peledak", "petasan", "gas bertekanan",
)
_MEDIUM_RISK = ("parfum", "cairan", "obat", "suplemen", "kosmetik", "daging", "elektronik")


def predict_item_risk(payload: PredictRiskRequest, model_version: str = "rf-v1") -> PredictRiskResponse:
    """Baseline dangerous goods risk scorer (ready to swap with DS joblib model)."""
    text = f"{payload.nama_barang} {payload.kategori}".lower()

    for kw in _HIGH_RISK:
        if kw in text:
            return PredictRiskResponse(
                risk_level="high",
                risk_score=0.92,
                is_dangerous=True,
                reason=f"Terdeteksi indikasi barang berisiko tinggi ({kw}).",
                model_version=model_version,
            )

    for kw in _MEDIUM_RISK:
        if kw in text:
            return PredictRiskResponse(
                risk_level="medium",
                risk_score=0.55,
                is_dangerous=False,
                reason=f"Perlu pemeriksaan regulasi negara tujuan ({kw}).",
                model_version=model_version,
            )

    return PredictRiskResponse(
        risk_level="low",
        risk_score=0.08,
        is_dangerous=False,
        reason="Barang umum tanpa indikator larangan khusus.",
        model_version=model_version,
    )
