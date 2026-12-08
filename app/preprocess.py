import math
import re
import unicodedata

_MAX_INPUT_CHARS = 2000
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:(?:\+|00)?62[ \t-]?8|08)\d(?:[\d \t-]{6,12}\d)(?!\d)"
    r"|(?<!\d)(?:\+82[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
    r"|(?<!\d)(?:\+60[ \t-]?|0)1\d(?:[ \t-]?\d){7,8}(?!\d)"
)
_RP_THOUSAND_RE = re.compile(r"\brp\.?\s*(\d{1,3}(?:\.\d{3})+)\b", re.IGNORECASE)
_RP_PLAIN_RE = re.compile(r"\brp\.?\s*(\d{4,12})\b", re.IGNORECASE)
_MONEY_UNIT_RE = re.compile(
    r"\b(?:rp\.?\s*)?(\d{1,3}(?:[.,]\d{3})+|\d{1,12}(?:[.,]\d{1,2})?)\s*(rb|ribu|jt|juta)\b",
    re.IGNORECASE,
)
_THOUSAND_GROUP_RE = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$")
_REPEAT_CHAR_RE = re.compile(r"([a-z])\1{2,}")
_DIGIT_ALPHA_RE = re.compile(r"(\d)([a-z])")
_PUNCT_SPACE_RE = re.compile(r"\s*([?!])\s*")

_ABBREVIATIONS = {
    r"\bkira2\b": "kira-kira",
    r"\bbrg\b": "barang",
    r"\bbbrp\b": "beberapa",
    r"\balmt\b": "alamat",
    r"\bpngrm\b": "pengirim",
    r"\bpnrm\b": "penerima",
}

_UNIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(biji|buah|pc)\b"), "pcs"),
    (re.compile(r"\b(kilo|kilogram|kgs)\b"), "kg"),
    (re.compile(r"\b(pak|pack|dus|kardus|kotak)\b"), "box"),
)

_SLANG_DICT: dict[str, str] = {
    "kira2": "kira-kira",
    "brg": "barang",
    "bbrp": "beberapa",
    "almt": "alamat",
    "pngrm": "pengirim",
    "pnrm": "penerima",
    "yg": "yang",
    "tdk": "tidak",
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "gk": "tidak",
    "dgn": "dengan",
    "dg": "dengan",
    "utk": "untuk",
    "bgt": "banget",
    "bisa2": "bisa-bisa",
    "udh": "sudah",
    "udah": "sudah",
    "sdh": "sudah",
    "blm": "belum",
    "kmrn": "kemarin",
    "skrg": "sekarang",
    "knp": "kenapa",
    "kpn": "kapan",
    "brp": "berapa",
    "tp": "tapi",
    "sy": "saya",
    "aku": "saya",
    "q": "saya",
    "dr": "dari",
    "dlm": "dalam",
    "sm": "sama",
    "sama2": "sama-sama",
    "krm": "kirim",
    "trims": "terima kasih",
    "makasih": "terima kasih",
    "tq": "terima kasih",
    "thx": "terima kasih",
    "min": "admin",
    "koq": "kok",
    "kog": "kok",
    "ad": "ada",
    "aja": "saja",
    "jg": "juga",
    "jd": "jadi",
    "krn": "karena",
    "karna": "karena",
    "sampe": "sampai",
    "nyampe": "sampai",
    "bkn": "bukan",
    "dl": "dulu",
    "lg": "lagi",
    "msk": "masuk",
    "otw": "dalam perjalanan",
}


def _normalize_money_match(match: re.Match[str]) -> str:
    raw_num = match.group(1)
    unit = match.group(2).lower()
    multiplier = 1_000 if unit in ("rb", "ribu") else 1_000_000

    try:
        if _THOUSAND_GROUP_RE.match(raw_num):
            num = float(raw_num.replace(".", "").replace(",", ""))
        else:
            num = float(raw_num.replace(",", "."))
        val = num * multiplier
        if not math.isfinite(val) or val > 10**15:
            return match.group(0)
        return str(int(round(val)))
    except (ValueError, OverflowError):
        return match.group(0)


def mask_pii(text: str) -> str:
    """Mask phone numbers and email addresses for safe logging and dataset anonymization."""
    if not isinstance(text, str):
        return ""
    out = _EMAIL_RE.sub("[EMAIL]", text)
    return _PHONE_RE.sub("[PHONE]", out)


def normalize_text(text: str) -> str:
    """Normalize shorthand abbreviations while preserving recipient phone numbers."""
    if not isinstance(text, str):
        return ""
    out = text.strip()
    for pat, repl in _ABBREVIATIONS.items():
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", out).strip()


def preprocess_for_intent(text: str) -> str:
    """Preprocessing pipeline identical to model_intent/src/preprocess.py (Checklist D5)."""
    if not isinstance(text, str):
        return ""
    text = text[:_MAX_INPUT_CHARS]

    out = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKC", text))
    out = _EMAIL_RE.sub("<EMAIL>", out)
    out = _PHONE_RE.sub("<TELP>", out).lower()
    out = _REPEAT_CHAR_RE.sub(r"\1", out)
    out = _MONEY_UNIT_RE.sub(_normalize_money_match, out)
    out = _RP_THOUSAND_RE.sub(lambda m: m.group(1).replace(".", ""), out)
    out = _RP_PLAIN_RE.sub(lambda m: m.group(1), out)
    out = _DIGIT_ALPHA_RE.sub(r"\1 \2", out)
    for pattern, repl in _UNIT_PATTERNS:
        out = pattern.sub(repl, out)
    out = _PUNCT_SPACE_RE.sub(r" \1 ", out)
    out = re.sub(r"[^a-z0-9<>?!\-\s]", " ", out)
    tokens = [_SLANG_DICT.get(tok, tok) for tok in out.split()]
    out = " ".join(tokens)
    return re.sub(r"\s+", " ", out).strip()


preprocess_text = preprocess_for_intent
