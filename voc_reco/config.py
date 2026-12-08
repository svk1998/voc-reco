"""Loads and validates config.yaml once. ${NAME} values are filled from environment variables."""
import datetime
import os
from pathlib import Path

import yaml

_cfg = None


class ConfigError(ValueError):
    pass


def _expand(value):
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, str):
        return os.path.expandvars(value)
    return value


def _get(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def validate(cfg) -> list:
    """Every problem in the config, as readable messages (empty list = valid)."""
    problems = []

    def need(key, kind=str):
        value = _get(cfg, key)
        if value is None or value == "":
            problems.append(f"{key}: missing")
        elif kind is not None and not isinstance(value, kind):
            problems.append(f"{key}: expected {getattr(kind, '__name__', kind)}, got {type(value).__name__}")
        return value

    def one_of(key, choices, default=None):
        value = _get(cfg, key)
        value = default if value is None else value
        if value not in choices:
            problems.append(f"{key}: must be one of {sorted(choices)}, got {value!r}")

    def number(key, lo=None, hi=None, required=True):
        value = _get(cfg, key)
        if value is None:
            if required:
                problems.append(f"{key}: missing")
            return
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{key}: expected a number, got {value!r}")
        elif (lo is not None and value < lo) or (hi is not None and value > hi):
            problems.append(f"{key}: must be between {lo} and {hi}, got {value}")

    if not isinstance(cfg, dict):
        return ["config: expected a mapping at the top level"]

    need("work_dir")
    need("domain.name")
    need("domain.description")
    if not (_get(cfg, "source.file") or _get(cfg, "source.query")):
        problems.append("source: set source.query (MySQL) or source.file (CSV/Excel)")
    for col in ("product", "market", "voc_text", "cause_text", "resolution_text"):
        need(f"source.columns.{col}")
    if not (_get(cfg, "source.columns.created_at") or _get(cfg, "source.columns.year")):
        problems.append("source.columns: set created_at or year")
    if not _get(cfg, "source.file") or _get(cfg, "service.taxonomy_source") == "mysql":
        need("mysql.url")

    one_of("llm.server", {"vllm", "ollama"})
    need("llm.base_url")
    need("llm.model")
    one_of("llm.json_mode", {"schema", "object", "none"}, default="schema")
    one_of("embedding.server", {"ollama", "openai"})
    need("embedding.base_url")
    need("embedding.model")
    if _get(cfg, "reranker.enabled") is not False:
        need("reranker.base_url")
        need("reranker.model")
    need("qdrant.url")
    need("qdrant.collection")

    for key in ("retrieval.k_dense", "retrieval.k_sparse", "retrieval.k_rerank", "retrieval.k_final"):
        number(key, lo=1)
    k_final, k_rerank = _get(cfg, "retrieval.k_final"), _get(cfg, "retrieval.k_rerank")
    if isinstance(k_final, int) and isinstance(k_rerank, int) and k_final > k_rerank:
        problems.append("retrieval.k_final: must not exceed retrieval.k_rerank")

    for key in ("classify.w_llm", "classify.w_knn"):
        number(key, lo=0)
    number("classify.w_clf", lo=0, required=False)
    number("classify.unknown_conf", lo=0, hi=1)
    number("classify.unknown_sim", lo=-1, hi=1)

    for key in ("split.valid_from", "split.test_from"):
        value = _get(cfg, key)
        if value:
            try:
                datetime.date.fromisoformat(str(value))
            except ValueError:
                problems.append(f"{key}: expected a date YYYY-MM-DD, got {value!r}")
    number("split.valid_frac", lo=0, hi=1)
    number("split.test_frac", lo=0, hi=1)
    fracs = [_get(cfg, "split.valid_frac"), _get(cfg, "split.test_frac")]
    if all(isinstance(f, (int, float)) for f in fracs) and sum(fracs) >= 1:
        problems.append("split: valid_frac + test_frac must be below 1")

    for year, weight in (_get(cfg, "playbook.year_weight") or {}).items():
        if not isinstance(weight, (int, float)):
            problems.append(f"playbook.year_weight.{year}: expected a number, got {weight!r}")
    number("playbook.min_support", lo=0)

    number("service.max_concurrent", lo=1, required=False)
    number("service.request_timeout_s", lo=1, required=False)
    if _get(cfg, "reply") is not None:
        number("reply.max_words", lo=10, required=False)
    for name, path_key in (("old_rag", "answer_path"), ("old_search", "hits_path")):
        if _get(cfg, f"compare.{name}.url") and _get(cfg, f"compare.{name}.{path_key}") is None:
            problems.append(f"compare.{name}.{path_key}: missing (use \"\" for the whole reply)")
    return problems


def load(path=None):
    global _cfg
    path = Path(path or os.environ.get("VOC_RECO_CONFIG", "config.yaml"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Copy config.example.yaml to config.yaml and edit it.")
    with open(path, encoding="utf-8") as f:
        cfg = _expand(yaml.safe_load(f))
    problems = validate(cfg)
    if problems:
        raise ConfigError(f"{path} has {len(problems)} problem(s):\n  - " + "\n  - ".join(problems))
    _cfg = cfg
    return _cfg


def set_config(cfg):
    """Use an in-memory config (tests)."""
    global _cfg
    _cfg = cfg


def get():
    if _cfg is None:
        load()
    return _cfg


class _Cfg:
    def __getitem__(self, key):
        return get()[key]

    def get(self, key, default=None):
        return get().get(key, default)


CFG = _Cfg()
