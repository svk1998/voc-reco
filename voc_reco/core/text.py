"""Text cleaning and PII masking shared by the offline pipeline and the service."""
import re
import unicodedata

import pandas as pd

from voc_reco.config import CFG

# Order matters: UUIDs before phone numbers, so device IDs aren't half-masked.
PII = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<ID>"),
    (re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"), "<MAC>"),
    # IPv4 with a first octet of 10-255, so app versions like 1.8.24.21 are kept
    (re.compile(r"(?<![\w.])(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}(?![\w]|\.\d)"),
     "<IP>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"(?<![\w.])(?:\+\d{1,3}[\s-]?)?(?:\d[\s-]?){9,14}\d(?![\w.])"), "<PHONE>"),
]
GREETING = re.compile(r"^(hi|hello|dear|hey|안녕하세요)\b[^,.!]{0,30}[,.!]?\s*", re.I)
SIGNOFF = re.compile(r"\b(thanks|thank you|regards|best regards|감사합니다)\b[^.!?]{0,40}$", re.I)


def clean_text(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"<[^>]+>", " ", s)                 # HTML tags
    for pattern, token in PII:
        s = pattern.sub(token, s)
    s = SIGNOFF.sub(" ", GREETING.sub(" ", s.strip()))
    return re.sub(r"\s+", " ", s).strip()


def norm_key(value, alias=None):
    """Lowercase, trim and map spelling variants (product, market)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    key = re.sub(r"\s+", " ", str(value).strip().lower())
    return (alias or {}).get(key, key)


def norm_product(value):
    return norm_key(value, CFG["source"].get("product_alias") or {})


def norm_market(value):
    return norm_key(value, CFG["source"].get("market_alias") or {})


def context_fields():
    """Optional device fields (device_type, app_version, os, model...) configured in source.context_columns."""
    return [k for k, v in (CFG["source"].get("context_columns") or {}).items() if v]


def _filled(value):
    return value is not None and value != "" and not (isinstance(value, float) and pd.isna(value))


def row_context(row) -> dict:
    """The configured context fields of a master-table row (dict), leaving out empty values."""
    return {k: row.get(k) for k in context_fields() if _filled(row.get(k))}


def context_str(ctx: dict) -> str:
    parts = [f"{k}={v}" for k, v in (ctx or {}).items() if v not in (None, "") and not (isinstance(v, float) and pd.isna(v))]
    return ", ".join(parts)
