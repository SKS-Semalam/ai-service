from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

IntentType = Literal["faq", "order", "escalation", "out_of_context", "greeting", "other"]
EscalationReason = Literal["complaint", "special_request", "dangerous_goods"]
RiskLevel = Literal["low", "medium", "high"]
SatuanType = Literal["pcs", "kg", "box", "pack", "botol", "unit"]

_SATUAN_ALIASES: dict[str, SatuanType] = {
    "pc": "pcs",
    "pcs": "pcs",
    "buah": "pcs",
    "biji": "pcs",
    "stel": "pcs",
    "pasang": "pcs",
    "potong": "pcs",
    "kg": "kg",
    "kilo": "kg",
    "kilogram": "kg",
    "box": "box",
    "dus": "box",
    "kardus": "box",
    "kotak": "box",
    "pack": "pack",
    "pak": "pack",
    "bungkus": "pack",
    "botol": "botol",
    "btl": "botol",
    "unit": "unit",
}


def _normalize_satuan(val: object) -> str | None:
    if val is None:
        return None
    cleaned = str(val).strip().lower()
    if not cleaned:
        return None
    return _SATUAN_ALIASES.get(cleaned, "pcs")


def _normalize_country(val: object) -> str | None:
    if val is None:
        return None
    cleaned = str(val).strip().upper()
    if not cleaned:
        return None
    if cleaned in ("KOREA", "KOREA SELATAN", "SOUTH KOREA", "SEOUL", "BUSAN", "DAEGU", "INCHEON"):
        return "KR"
    if cleaned in ("MALAYSIA", "KUALA LUMPUR", "PENANG", "JOHOR", "MELAKA", "SELANGOR"):
        return "MY"
    return cleaned


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ItemDraft(BaseModel):
    nama_barang: str | None = None
    kategori: str | None = None
    jumlah: int | None = None
    satuan: str | None = None
    estimasi_nilai: int | None = None
    negara_tujuan: str | None = None
    nama_pengirim: str | None = None
    alamat_pengirim: str | None = None
    no_telp_pengirim: str | None = None
    nama_penerima: str | None = None
    alamat_tujuan: str | None = None
    no_telp_penerima: str | None = None
    kode_pos_penerima: str | None = None
    pccc: str | None = None
    berat_kg: float | None = None
    brand_info: str | None = None


class ItemExtracted(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nama_barang: str = Field(..., min_length=2, max_length=120)
    kategori: str = Field(..., min_length=2, max_length=60)
    jumlah: int = Field(..., ge=1, le=100000)
    satuan: SatuanType = "pcs"
    negara_tujuan: str = Field(..., pattern=r"^[A-Z]{2}$")
    nama_pengirim: str = Field(..., min_length=2, max_length=120)
    alamat_pengirim: str = Field(..., min_length=5, max_length=300)
    nama_penerima: str = Field(..., min_length=2, max_length=120)
    alamat_tujuan: str = Field(..., min_length=5, max_length=300)
    no_telp_penerima: str = Field(..., min_length=8, max_length=30, pattern=r"^[+\d][\d\s-]{7,29}$")

    # Field opsional sesuai database_schema_erd.html (tidak masuk missing_fields)
    estimasi_nilai: int | None = Field(default=None, ge=0)
    berat_kg: float | None = Field(default=None, ge=0.0, le=10000.0)
    no_telp_pengirim: str | None = Field(default=None, max_length=30)
    kode_pos_penerima: str | None = Field(default=None, max_length=20)
    pccc: str | None = Field(default=None, max_length=20)
    brand_info: str | None = Field(default=None, max_length=120)

    @field_validator("satuan", mode="before")
    @classmethod
    def _clean_satuan(cls, v: object) -> str:
        return _normalize_satuan(v) or "pcs"

    @field_validator("negara_tujuan", mode="before")
    @classmethod
    def _clean_negara(cls, v: object) -> str | None:
        return _normalize_country(v)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(..., min_length=1, max_length=100)
    message: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=10)
    pending_items: list[ItemDraft] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    intent: IntentType
    extracted_items: list[ItemExtracted] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    partial_items: list[ItemDraft] | None = None
    escalate: bool = False
    escalation_reason: EscalationReason | None = None
    model: str
    latency_ms: int


class ExtractRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(..., min_length=1, max_length=2000)


class ExtractResponse(BaseModel):
    extracted_items: list[ItemExtracted] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)


class PredictRiskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nama_barang: str = Field(..., min_length=2, max_length=120)
    kategori: str = Field(..., min_length=2, max_length=60)
    negara_tujuan: str | None = Field(default=None, pattern=r"^[A-Z]{2}$")
    arah_pengiriman: Literal["ID_KR", "KR_ID"] | None = None
    channel: str | None = None
    jumlah: int | None = Field(default=None, ge=1)
    satuan: str | None = None
    bentuk_barang: str | None = None
    mengandung_baterai: str | None = None
    mengandung_daging: str | None = None
    jenis_kemasan: str | None = None
    izin_edar: str | None = None
    tier_merek: str | None = None
    segmen_pelanggan: str | None = None
    harga_satuan_idr: float | None = Field(default=None, ge=0)
    nilai_total_usd: float | None = Field(default=None, ge=0)
    berat_kg: float | None = Field(default=None, ge=0)
    volume_total_ml: float | None = Field(default=None, ge=0)
    kadar_alkohol_pct: float | None = Field(default=None, ge=0, le=100)
    kapasitas_baterai_wh: float | None = Field(default=None, ge=0)
    rasio_harga_vs_referensi: float | None = Field(default=None, ge=0)
    jumlah_item_order: int | None = Field(default=None, ge=1)
    total_pcs_kosmetik_order: int | None = Field(default=None, ge=0)
    total_berat_pangan_order_kg: float | None = Field(default=None, ge=0)
    nilai_order_usd: float | None = Field(default=None, ge=0)


class PredictRiskResponse(BaseModel):
    risk_level: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0)
    is_dangerous: bool
    reason: str | None = None
    model_version: str
    ds_label: Literal["ALLOWED", "RESTRICTED", "PROHIBITED"] | None = None
    guardrail_triggered: str | None = None
    recommended_action: str | None = None
