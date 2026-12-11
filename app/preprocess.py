import re
from typing import Mapping

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+|00)?62[ \t-]?8|08)\d(?:[\d \t-]{6,12}\d)(?!\d)"
    r"|(?<!\d)(?:\+82[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
    r"|(?<!\d)(?:\+60[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
)
_PCCC_RE = re.compile(r"\bP\d{12}\b", re.IGNORECASE)

_ABBREVIATIONS = {
    r"\bkira2\b": "kira-kira",
    r"\bbrg\b": "barang",
    r"\bbbrp\b": "beberapa",
    r"\balmt\b": "alamat",
    r"\bpngrm\b": "pengirim",
    r"\bpnrm\b": "penerima",
}

_ENTITY_MASK_MAP: tuple[tuple[str, str], ...] = (
    ("alamat_pengirim", "[SENDER_ADDRESS]"),
    ("alamat_tujuan", "[CONSIGNEE_ADDRESS]"),
    ("nama_pengirim", "[SENDER_NAME]"),
    ("nama_penerima", "[CONSIGNEE_NAME]"),
    ("no_telp_pengirim", "[PHONE]"),
    ("no_telp_penerima", "[PHONE]"),
    ("pccc", "[PCCC]"),
)


def mask_pii(text: str, extra_values: Mapping[str, object] | None = None) -> str:
    """Mask phone numbers (ID/KR/MY), emails, PCCC, and extracted personal entities for safe logging."""
    if not isinstance(text, str):
        return ""
    out = _EMAIL_RE.sub("[EMAIL]", text)
    out = _PHONE_RE.sub("[PHONE]", out)
    out = _PCCC_RE.sub("[PCCC]", out)

    if extra_values:
        for field, placeholder in _ENTITY_MASK_MAP:
            val = extra_values.get(field)
            if isinstance(val, str):
                cleaned = val.strip()
                if len(cleaned) >= 2:
                    out = re.sub(re.escape(cleaned), placeholder, out, flags=re.IGNORECASE)
    return out


def normalize_text(text: str) -> str:
    """Normalize shorthand abbreviations while preserving recipient phone numbers and addresses."""
    out = text.strip()
    for pat, repl in _ABBREVIATIONS.items():
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()
