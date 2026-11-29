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


class PredictRiskResponse(BaseModel):
    risk_level: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0)
    is_dangerous: bool
    reason: str | None = None
    model_version: str
