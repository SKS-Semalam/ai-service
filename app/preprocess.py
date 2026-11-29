import re

_PHONE_RE = re.compile(r"(?:\+62|62|0)8\d{7,11}")

_ABBREVIATIONS = {
    r"\bkira2\b": "kira-kira",
    r"\bbrg\b": "barang",
    r"\bbbrp\b": "beberapa",
    r"\balmt\b": "alamat",
    r"\bpngrm\b": "pengirim",
    r"\bpnrm\b": "penerima",
}


def mask_pii(text: str) -> str:
    """Mask phone numbers for safe logging and dataset anonymization."""
    return _PHONE_RE.sub("[PHONE]", text)


def normalize_text(text: str) -> str:
    """Normalize shorthand abbreviations while preserving recipient phone numbers."""
    out = text.strip()
    for pat, repl in _ABBREVIATIONS.items():
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()
