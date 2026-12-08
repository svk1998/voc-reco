"""Normalized English summaries of VoC text; the same prompt is used offline and online."""
import hashlib

from voc_reco.clients.llm import chat_json, map_json, summary_schema
from voc_reco.core.prompts import SUMMARY, domain
from voc_reco.core.text import context_str

MAX_CHARS = 1500


def text_hash(text, ctx: dict) -> str:
    return hashlib.md5(f"{text}|{context_str(ctx)}".encode("utf-8")).hexdigest()


def _prompt(chunk):
    lines = []
    for i, (text, ctx) in enumerate(chunk, 1):
        meta = context_str(ctx)
        lines.append(f"{i}. [{meta}] {text[:MAX_CHARS]}" if meta else f"{i}. {text[:MAX_CHARS]}")
    return SUMMARY.format(domain=domain(), msgs="\n".join(lines))


def summarize_items(items, batch_size=10, progress=True):
    """items: list of (voc_clean, context_dict). Returns one summary per item.

    If the LLM fails for an item, the cleaned text itself (cut to 300 chars) is used,
    so retrieval still works.
    """
    chunks = [items[s:s + batch_size] for s in range(0, len(items), batch_size)]
    prompts = [_prompt(c) for c in chunks]
    if len(prompts) == 1 and not progress:
        results = [chat_json(prompts[0], schema=summary_schema())]
    else:
        results = map_json(prompts, schema=summary_schema(), desc="summarize")
    out = []
    for chunk, res in zip(chunks, results):
        got = {o.get("i"): (o.get("summary") or "").strip() for o in (res or {}).get("items", [])}
        out += [got.get(i) or text[:300] for i, (text, _) in enumerate(chunk, 1)]
    return out
