from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

IntentType = Literal["faq", "order", "escalation", "out_of_context", "greeting", "other"]
EscalationReason = Literal["complaint", "special_request", "dangerous_goods"]
RiskLevel = Literal["low", "medium", "high"]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ItemDraft(BaseModel):
    nama_barang: str | None = None
    nama_pengirim: str | None = None
    alamat_pengirim: str | None = None
    nama_penerima: str | None = None
    alamat_tujuan: str | None = None
    no_telp_penerima: str | None = None


class ItemExtracted(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nama_barang: str = Field(..., min_length=2, max_length=120)
    nama_pengirim: str = Field(..., min_length=2, max_length=100)
    alamat_pengirim: str = Field(..., min_length=5, max_length=300)
    nama_penerima: str = Field(..., min_length=2, max_length=100)
    alamat_tujuan: str = Field(..., min_length=5, max_length=300)
    no_telp_penerima: str = Field(..., min_length=8, max_length=20, pattern=r"^[+\d][\d\s-]{7,19}$")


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
