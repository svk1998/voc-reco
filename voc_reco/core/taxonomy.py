"""Load and format cause/resolution taxonomies."""
import pandas as pd

from voc_reco.core import workspace as ws

UNKNOWN = {"cause": "CAUSE_UNKNOWN", "resolution": "RES_NO_ACTION"}
OTHER = {"cause": "CAUSE_OTHER", "resolution": "RES_OTHER"}
NEEDS_REVIEW = "NEEDS_REVIEW"
SKIP_CAUSES = {"CAUSE_UNKNOWN", NEEDS_REVIEW}

CATCH_ALL = {
    "cause": [
        ("CAUSE_UNKNOWN", "GENERAL", "Unknown cause",
         "The record gives no usable root cause (e.g. 'NA', 'checked', 'resolved')."),
        ("CAUSE_OTHER", "GENERAL", "Other cause", "A clear root cause that fits no other code."),
    ],
    "resolution": [
        ("RES_NO_ACTION", "GENERAL", "No action or information only",
         "No fix was applied; the customer was only informed, or the case was closed."),
        ("RES_OTHER", "GENERAL", "Other resolution", "A clear action that fits no other code."),
    ],
}

COLUMNS = ["code", "category", "name", "definition", "include", "exclude",
           "standard_steps", "customer_steps", "owner_team", "n_rows", "taxonomy_version"]


def gold_resolutions(row) -> set:
    """The recorded resolution codes of a labeled row (dict): primary + optional second code."""
    return {c for c in (row.get("resolution_code"), row.get("resolution_code_2"))
            if isinstance(c, str) and c != NEEDS_REVIEW}


def load(field, source="work") -> pd.DataFrame:
    if source == "mysql":
        from voc_reco.clients import db
        df = db.read_sql("SELECT * FROM reco_taxonomy WHERE kind = :kind", {"kind": field})
        if df.empty:
            raise RuntimeError(f"reco_taxonomy has no '{field}' rows; run `publish` first")
        latest = max(df["taxonomy_version"].unique(), key=version_key)
        df = df[df["taxonomy_version"] == latest].rename(
            columns={"include_text": "include", "exclude_text": "exclude"})
    else:
        df = ws.read(ws.taxonomy_file(field))
    for col in COLUMNS:
        if col not in df:
            df[col] = ""
    return df.fillna({"exclude": "", "include": "", "definition": "", "standard_steps": "", "customer_steps": "",
                      "category": ""})


def prompt_text(tax: pd.DataFrame) -> str:
    lines = []
    for r in tax.itertuples():
        line = f"{r.code}: {r.definition}"
        if str(r.exclude).strip():
            line += f" | NOT: {r.exclude}"
        lines.append(line)
    return "\n".join(lines)


def version(tax: pd.DataFrame) -> str:
    v = tax["taxonomy_version"].dropna().astype(str)
    return v.iloc[0] if len(v) else "v0"


def version_key(v: str):
    try:
        return tuple(int(x) for x in str(v).lstrip("v").split("."))
    except ValueError:
        return (-1,)


def next_version(current: str) -> str:
    """v1.0 -> v1.1; anything else (draft) -> v1.0."""
    try:
        major, minor = current.lstrip("v").split(".")
        return f"v{int(major)}.{int(minor) + 1}"
    except ValueError:
        return "v1.0"
