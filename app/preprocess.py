import re

_PHONE_RE = re.compile(r"(?:\+62|62|0)8\d{7,11}")
_JUTA_RE = re.compile(r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(?:jt|juta)\b", re.IGNORECASE)
_RIBU_RE = re.compile(r"(?:rp\.?\s*)?(\d+(?:[.,]\d+)?)\s*(?:rb|ribu)\b", re.IGNORECASE)
_RP_RE = re.compile(r"\brp\.?\s*(\d{1,3}(?:\.\d{3})+|\d+)\b", re.IGNORECASE)

_ABBREVIATIONS = {
    r"\bkira2\b": "kira-kira",
    r"\bbrg\b": "barang",
    r"\bbbrp\b": "beberapa",
    r"\bjml\b": "jumlah",
    r"\best\b": "estimasi",
}

_UNIT_MAP = {
    "pcs": "pcs", "pc": "pcs", "biji": "pcs", "buah": "pcs", "unit": "pcs", "item": "pcs",
    "kg": "kg", "kilo": "kg", "kilogram": "kg",
    "box": "box", "dus": "box", "kardus": "box", "kotak": "box",
    "pasang": "pasang", "psg": "pasang",
}


def mask_pii(text: str) -> str:
    """Mask Indonesian phone numbers so PII never reaches LLM or logs."""
    return _PHONE_RE.sub("[PHONE]", text)


def normalize_unit(unit: str) -> str:
    """Map common Indonesian unit aliases to API_CONTRACT satuan enum."""
    return _UNIT_MAP.get(unit.strip().lower(), "lainnya")


def _scale(match: re.Match, factor: int) -> str:
    return str(int(round(float(match.group(1).replace(",", ".")) * factor)))


def normalize_text(text: str) -> str:
    """Normalize shorthand currencies, abbreviations, and mask phone numbers."""
    out = mask_pii(text).strip()
    out = _JUTA_RE.sub(lambda m: _scale(m, 1_000_000), out)
    out = _RIBU_RE.sub(lambda m: _scale(m, 1_000), out)
    out = _RP_RE.sub(lambda m: m.group(1).replace(".", ""), out)
    for pat, repl in _ABBREVIATIONS.items():
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()
