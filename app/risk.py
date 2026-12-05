from functools import lru_cache
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from app.schemas import PredictRiskRequest, PredictRiskResponse, RiskLevel

_MODELS_DIR = Path(__file__).parent / "models"
_MODEL_PATH = _MODELS_DIR / "risk_model.joblib"
_META_PATH = _MODELS_DIR / "model_meta.json"

_DS_LABELS = ["ALLOWED", "RESTRICTED", "PROHIBITED"]
_LABEL_TO_RISK_LEVEL: dict[str, RiskLevel] = {
    "ALLOWED": "low",
    "RESTRICTED": "medium",
    "PROHIBITED": "high",
}
_ACTIONS: dict[str, str] = {
    "ALLOWED": "Lanjut, status Pending untuk approve admin",
    "RESTRICTED": "Cek dokumen/izin/kuantitas; info biaya & syarat ke pelanggan",
    "PROHIBITED": "Tolak / eskalasi ke Admin WhatsApp",
}

_KATEGORI_MAP: dict[str, str] = {
    "makanan": "makanan_minuman",
    "makanan & minuman": "makanan_minuman",
    "makanan_minuman": "makanan_minuman",
    "minuman": "makanan_minuman",
    "kosmetik": "kosmetik_perawatan",
    "kosmetik & perawatan": "kosmetik_perawatan",
    "kosmetik_perawatan": "kosmetik_perawatan",
    "skincare": "kosmetik_perawatan",
    "elektronik": "elektronik",
    "elektronik & baterai": "elektronik",
    "obat": "obat_suplemen",
    "obat & suplemen": "obat_suplemen",
    "obat_suplemen": "obat_suplemen",
    "suplemen": "obat_suplemen",
    "pakaian": "pakaian",
    "fashion": "pakaian",
    "pakaian & tekstil": "pakaian",
}

_DEFAULTS: dict[str, object] = {
    "channel": "kargo_konsolidasi",
    "satuan": "pcs",
    "bentuk_barang": "padat",
    "mengandung_baterai": "tidak",
    "mengandung_daging": "tidak_diketahui",
    "jenis_kemasan": "tidak_diketahui",
    "izin_edar": "tidak_relevan",
    "tier_merek": "non_brand",
    "segmen_pelanggan": "pekerja_migran",
    "jumlah": 1,
    "harga_satuan_idr": 50000.0,
    "berat_kg": 0.5,
    "volume_total_ml": np.nan,
    "kadar_alkohol_pct": 0.0,
    "kapasitas_baterai_wh": np.nan,
    "rasio_harga_vs_referensi": 1.0,
    "jumlah_item_order": 1,
    "total_pcs_kosmetik_order": 0,
    "total_berat_pangan_order_kg": 0.0,
}

_UNIVERSAL_PROHIBITED_RE = re.compile(
    r"\b("
    r"ganja|narkoba|narkotika|sabu|ekstasi|psikotropika|"
    r"senjata\s+tajam|senjata\s+api|pisau\s+lipat|belati|amunisi|"
    r"baterai\s+lithium\s+cair|bahan\s+peledak|"
    r"aerosol|semprotan\s+anti\s+nyamuk"
    r")\b",
    re.IGNORECASE,
)


def _normalize_kategori(kategori: str) -> str:
    key = kategori.strip().lower()
    return _KATEGORI_MAP.get(key, key.replace(" ", "_"))


def _resolve_arah(payload: PredictRiskRequest) -> str:
    if payload.arah_pengiriman:
        return payload.arah_pengiriman
    if payload.negara_tujuan == "ID":
        return "KR_ID"
    return "ID_KR"


def _add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["log_nilai"] = np.log1p(X["nilai_total_usd"])
    X["log_jumlah"] = np.log1p(X["jumlah"])
    X["wh_missing"] = X["kapasitas_baterai_wh"].isna().astype(int)
    X["wh_gt100"] = (X["kapasitas_baterai_wh"] > 100).astype(int)
    X["alk_gt70"] = (X["kadar_alkohol_pct"] > 70).astype(int)
    X["harga_anomali"] = ((X["tier_merek"] != "non_brand") & (X["rasio_harga_vs_referensi"] < 0.35)).astype(int)
    return X


def _apply_guardrail(X: pd.DataFrame) -> int:
    """Deterministic safety & regulatory guardrails from go_saudagar_risk + universal DG rules."""
    lvl = 0
    row = X.iloc[0]
    arah = row["arah_pengiriman"]

    if pd.notna(row["kapasitas_baterai_wh"]) and float(row["kapasitas_baterai_wh"]) > 100:
        lvl = max(lvl, 2)
    if pd.notna(row["kadar_alkohol_pct"]) and float(row["kadar_alkohol_pct"]) > 70:
        lvl = max(lvl, 2)
    if _UNIVERSAL_PROHIBITED_RE.search(str(row["nama_barang"])):
        lvl = max(lvl, 2)
    if arah == "KR_ID" and row["kategori"] == "kosmetik_perawatan" and float(row["total_pcs_kosmetik_order"]) > 20:
        lvl = max(lvl, 1)
    if arah == "KR_ID" and row["kategori"] == "makanan_minuman" and float(row["total_berat_pangan_order_kg"]) > 5:
        lvl = max(lvl, 1)
    if arah == "ID_KR" and float(row["nilai_total_usd"]) > 2000:
        lvl = max(lvl, 1)
    if arah == "KR_ID" and float(row["nilai_total_usd"]) > 1500:
        lvl = max(lvl, 1)

    return lvl


@lru_cache(maxsize=1)
def load_risk_model():
    """Load trained scikit-learn bundle once at startup."""
    if not _MODEL_PATH.exists():
        return None
    return joblib.load(_MODEL_PATH)


@lru_cache(maxsize=1)
def get_loaded_model_version(default_version: str = "hgb-ds-v1") -> str:
    bundle = load_risk_model()
    if isinstance(bundle, dict):
        name = bundle.get("model_name") or default_version
        rows = bundle.get("trained_rows")
        return f"{name}-ds ({rows} rows)" if rows else str(name)
    if _META_PATH.exists():
        try:
            meta = json.loads(_META_PATH.read_text(encoding="utf-8"))
            return str(meta.get("selected_version") or default_version)
        except Exception:
            pass
    return default_version


def predict_item_risk(payload: PredictRiskRequest, model_version: str = "hgb-ds-v1") -> PredictRiskResponse:
    """Score prohibited/restricted goods risk using the integrated go_saudagar_risk hybrid pipeline."""
    bundle = load_risk_model()
    if bundle is None or not isinstance(bundle, dict) or "model" not in bundle:
        raise RuntimeError("ML risk model artifact is not loaded.")

    labels = list(bundle.get("labels") or _DS_LABELS)
    threshold_prohibited = float(bundle.get("threshold_prohibited", 0.4))
    features = list(bundle["features"])
    model = bundle["model"]

    row: dict[str, object] = {
        **_DEFAULTS,
        "nama_barang": payload.nama_barang.strip(),
        "kategori": _normalize_kategori(payload.kategori),
        "arah_pengiriman": _resolve_arah(payload),
    }

    optional_fields = payload.model_dump(
        exclude={"nama_barang", "kategori", "negara_tujuan", "arah_pengiriman"},
        exclude_none=True,
    )
    row.update(optional_fields)

    if "nilai_total_usd" not in optional_fields:
        row["nilai_total_usd"] = float(row["harga_satuan_idr"]) * float(row["jumlah"]) / 16500.0
    if "nilai_order_usd" not in optional_fields:
        row["nilai_order_usd"] = row["nilai_total_usd"]

    X = _add_features(pd.DataFrame([row])[features])
    raw_probs = model.predict_proba(X)[0]
    cls = [labels[c] if isinstance(c, (int, np.integer)) else c for c in list(model.classes_)]
    probs = {lbl: float(raw_probs[cls.index(lbl)]) for lbl in labels}

    ml_idx = int(np.argmax([probs[lbl] for lbl in labels]))
    if probs["PROHIBITED"] >= threshold_prohibited:
        ml_idx = 2
    elif ml_idx == 2:
        ml_idx = 1

    guardrail_lvl = _apply_guardrail(X)
    final_idx = max(ml_idx, guardrail_lvl)
    ds_label = labels[final_idx]
    risk_level = _LABEL_TO_RISK_LEVEL[ds_label]

    # Business-weighted risk score in [0.0, 1.0], ensuring consistency if guardrail escalated to PROHIBITED.
    score = round(min(1.0, max(0.0, 0.5 * probs["RESTRICTED"] + probs["PROHIBITED"])), 4)
    if guardrail_lvl == 2 and score < 0.7:
        score = 1.0
    elif guardrail_lvl == 1 and score < 0.4:
        score = 0.5

    if ds_label == "PROHIBITED":
        reason = "Model DS Hibrida mendeteksi barang terlarang (PROHIBITED)."
    elif ds_label == "RESTRICTED":
        reason = "Model DS Hibrida menandai barang dibatasi/butuh izin (RESTRICTED)."
    else:
        reason = "Model DS Hibrida menilai barang aman untuk pengiriman reguler (ALLOWED)."

    return PredictRiskResponse(
        risk_level=risk_level,
        risk_score=score,
        is_dangerous=(risk_level == "high"),
        reason=reason,
        model_version=get_loaded_model_version(model_version),
        ds_label=ds_label,
        guardrail_triggered=labels[guardrail_lvl] if guardrail_lvl > 0 else None,
        recommended_action=_ACTIONS[ds_label],
    )
