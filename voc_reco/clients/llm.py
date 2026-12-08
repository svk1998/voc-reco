"""Chat client for Qwen served by vLLM (OpenAI-compatible API) or Ollama (native API).

Every call asks for JSON. With json_mode=schema the server enforces the schema
(vLLM guided decoding / Ollama `format`), so codes outside an enum can't appear.
"""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from voc_reco.config import CFG
from voc_reco.clients.net import ServiceError, post_json

log = logging.getLogger(__name__)

THINK = re.compile(r"<think>.*?</think>", re.S)
FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class LLMError(RuntimeError):
    pass


def parse_json(text):
    """Parse the model reply, ignoring Qwen <think> blocks and code fences."""
    text = THINK.sub("", text or "").strip()
    if text.startswith("<think>"):
        raise LLMError("reply ended inside a <think> block; raise max_tokens or disable thinking")
    text = FENCE.sub("", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}|\[.*\]", text, re.S)
    if not match:
        raise LLMError(f"no JSON in reply: {text[:200]!r}")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as e:
        raise LLMError(f"invalid JSON: {e}; reply starts {text[:200]!r}") from e


def chat(prompt, schema=None, system=None, max_tokens=None):
    c = CFG["llm"]
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    max_tokens = max_tokens or c.get("max_tokens", 4096)
    base = c["base_url"].rstrip("/")
    timeout = c.get("timeout_s", 300)

    if c["server"] == "ollama":
        body = {"model": c["model"], "messages": messages, "stream": False,
                "options": {"temperature": c.get("temperature", 0.1),
                            "num_ctx": c.get("context_length", 32768),
                            "num_predict": max_tokens}}
        if c.get("disable_thinking"):
            body["think"] = False
        if schema is not None and c.get("json_mode", "schema") != "none":
            body["format"] = schema if c.get("json_mode", "schema") == "schema" else "json"
        return post_json(f"{base}/api/chat", body, c.get("api_key", ""), timeout)["message"]["content"]

    body = {"model": c["model"], "messages": messages,
            "temperature": c.get("temperature", 0.1), "max_tokens": max_tokens}
    if c.get("disable_thinking"):
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if schema is not None:
        if c.get("json_mode", "schema") == "schema":
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "output", "schema": schema}}
        elif c.get("json_mode") == "object":
            body["response_format"] = {"type": "json_object"}
    reply = post_json(f"{base}/v1/chat/completions", body, c.get("api_key", ""), timeout)
    return reply["choices"][0]["message"]["content"]


def chat_json(prompt, schema=None, retries=2, **kw):
    err = None
    for _ in range(retries + 1):
        try:
            return parse_json(chat(prompt, schema=schema, **kw))
        except LLMError as e:
            err = e
    raise LLMError(f"no valid JSON after {retries + 1} tries: {err}")


def map_json(prompts, schema=None, desc="LLM", **kw):
    """Run many prompts in parallel. Returns results in order; None where a prompt failed."""
    def one(prompt):
        try:
            return chat_json(prompt, schema=schema, **kw)
        except (LLMError, ServiceError) as e:
            log.warning("LLM call failed: %s", e)
            return None

    workers = CFG["llm"].get("concurrency", 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(one, prompts), total=len(prompts), desc=desc))


# ---------- JSON schemas ----------

def _code_field(codes):
    return {"type": "string", "enum": sorted(codes)} if codes else {"type": "string"}


def label_schema(codes, with_second=False):
    item = {"i": {"type": "integer"}, "code": _code_field(codes), "confidence": {"type": "number"}}
    required = ["i", "code", "confidence"]
    if with_second:
        item["code_2"] = _code_field(list(codes) + ["NONE"]) if codes else {"type": "string"}
    return {"type": "object", "required": ["items"],
            "properties": {"items": {"type": "array", "items": {
                "type": "object", "required": required, "properties": item}}}}


def summary_schema():
    return {"type": "object", "required": ["items"],
            "properties": {"items": {"type": "array", "items": {
                "type": "object", "required": ["i", "summary"],
                "properties": {"i": {"type": "integer"}, "summary": {"type": "string"}}}}}}


def classify_schema(codes):
    return {"type": "object", "required": ["causes"],
            "properties": {"causes": {"type": "array", "maxItems": 3, "items": {
                "type": "object", "required": ["code", "confidence", "reason"],
                "properties": {"code": _code_field(codes), "confidence": {"type": "number"},
                               "reason": {"type": "string"}}}}}}


def compose_schema(codes):
    return {"type": "object", "required": ["recommendations", "escalate"],
            "properties": {
                "recommendations": {"type": "array", "maxItems": 3, "items": {
                    "type": "object",
                    "required": ["resolution_code", "title", "steps", "why", "supporting_cases"],
                    "properties": {"resolution_code": _code_field(codes), "title": {"type": "string"},
                                   "steps": {"type": "array", "items": {"type": "string"}},
                                   "why": {"type": "string"},
                                   "supporting_cases": {"type": "array", "items": {"type": "string"}}}}},
                "escalate": {"type": "boolean"}}}


def reply_schema(codes):
    return {"type": "object", "required": ["language", "reply", "used_resolutions"],
            "properties": {"language": {"type": "string"}, "reply": {"type": "string"},
                           "used_resolutions": {"type": "array", "items": _code_field(codes)}}}


def free_schema():
    return {"type": "object"}
