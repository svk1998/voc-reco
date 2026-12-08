"""CLI dispatch, doctor checks, and every prompt template formatting cleanly."""
import string
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

from voc_reco.app import cli, doctor
from voc_reco import config
from voc_reco.core import prompts

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


# ---------- prompts ----------

PROMPTS = ["NAME", "CATEGORIES", "SAME_PAIR", "LABEL", "CRITIC", "SUMMARY", "CLASSIFY", "COMPOSE", "REPLY", "JUDGE"]


@pytest.mark.parametrize("name", PROMPTS)
def test_every_prompt_formats(name):
    template = getattr(prompts, name)
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    text = template.format(**{f: f"<{f}>" for f in fields})
    assert "JSON" in text and all(f"<{f}>" in text for f in fields)


def test_domain_text_comes_from_config(cfg):
    cfg["domain"].update(name="Test devices", description="  Line one.\n  Line two. ")
    assert prompts.domain() == "Test devices. Line one. Line two."
    assert "ONBOARDING" in prompts.areas("cause") and "RESET" in prompts.areas("resolution")


# ---------- CLI ----------

@pytest.fixture
def config_file(cfg, tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    yield path
    config.set_config(cfg)


def record(monkeypatch, module, attr, calls):
    import importlib
    mod = importlib.import_module(module)
    monkeypatch.setattr(mod, attr, lambda *a, **kw: calls.append((f"{module.split('.')[-1]}.{attr}", a, kw)))


@pytest.mark.parametrize("argv, target, args, kwargs", [
    (["extract"], ("voc_reco.offline.extract", "run"), (), {}),
    (["cluster", "cause", "--min-size", "5"], ("voc_reco.offline.cluster", "run"), ("cause", 5), {}),
    (["name", "resolution"], ("voc_reco.offline.name", "run"), ("resolution",), {}),
    (["apply-taxonomy", "cause", "--src", "d.xlsx"], ("voc_reco.offline.apply_taxonomy", "run"), ("cause", "d.xlsx"), {}),
    (["label", "cause", "--force"], ("voc_reco.offline.label", "run"), ("cause", True), {}),
    (["check-taxonomy", "resolution"], ("voc_reco.offline.check", "run"), ("resolution",), {}),
    (["summarize"], ("voc_reco.offline.summarize", "run"), (), {}),
    (["playbook"], ("voc_reco.offline.playbook", "run"), (), {}),
    (["customer-steps-template", "--min-rows", "7"], ("voc_reco.core.customer_steps", "write_template"), (7,), {}),
    (["train-classifier", "--all"], ("voc_reco.offline.train_classifier", "run"), ("all",), {}),
    (["index", "--keep"], ("voc_reco.offline.index", "run"), (), {"recreate": False}),
    (["evaluate", "--split", "test", "-n", "5"], ("voc_reco.evaluation.evaluate", "run"), ("test", 5, None), {}),
    (["review-replies", "-n", "3"], ("voc_reco.evaluation.evaluate", "review_replies"), ("test", 3), {}),
    (["judge", "-n", "4"], ("voc_reco.evaluation.judge", "run"), ("test", 4), {}),
    (["judge-agreement", "j.xlsx"], ("voc_reco.evaluation.judge", "agreement"), ("j.xlsx",), {}),
    (["compare", "-n", "2", "--no-judge"], ("voc_reco.evaluation.compare", "run"), ("test", 2), {"judge": False}),
    (["publish"], ("voc_reco.offline.publish", "run"), (), {}),
    (["doctor"], ("voc_reco.app.doctor", "run"), (), {}),
])
def test_cli_dispatch(config_file, monkeypatch, argv, target, args, kwargs):
    calls = []
    record(monkeypatch, *target, calls)
    cli.main(["--config", str(config_file), *argv])
    assert calls == [(f"{target[0].split('.')[-1]}.{target[1]}", args, kwargs)]


def test_cli_weekly_runs_every_step_in_order(config_file, monkeypatch, cfg):
    cfg["trained_classifier"]["enabled"] = True
    config_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    calls = []
    for module in ("extract", "label", "summarize", "playbook", "train_classifier", "index", "publish"):
        record(monkeypatch, f"voc_reco.offline.{module}", "run", calls)
    cli.main(["--config", str(config_file), "weekly"])
    assert [c[0] for c in calls] == ["extract.run", "label.run", "label.run", "summarize.run", "playbook.run",
                                     "train_classifier.run", "index.run", "publish.run"]
    assert calls[1][1] == ("cause",) and calls[5][1] == ("all",) and calls[6][2] == {"recreate": False}


def test_cli_serve_starts_uvicorn(config_file, monkeypatch):
    started = {}
    fake = types.ModuleType("uvicorn")
    fake.run = lambda app, host, port: started.update(app=app, host=host, port=port)
    monkeypatch.setitem(sys.modules, "uvicorn", fake)
    cli.main(["--config", str(config_file), "serve", "--port", "9999"])
    assert started == {"app": "voc_reco.app.service:app", "host": "0.0.0.0", "port": 9999}


def test_cli_rejects_an_invalid_config(config_file, cfg):
    bad = dict(cfg, llm={**cfg["llm"], "server": "nope"})
    config_file.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(config.ConfigError, match="llm.server"):
        cli.main(["--config", str(config_file), "playbook"])


# ---------- doctor ----------

@pytest.fixture
def healthy(cfg, monkeypatch):
    from voc_reco.clients import embed, llm, rerank, store
    cfg["source"]["file"] = "voc.csv"                          # skip the MySQL check
    cfg["llm"].update(server="vllm", model="LLM_MODEL_NAME")

    def fake_get(url, api_key="", timeout=10):
        if url.endswith("/api/tags"):
            raise OSError("not ollama")
        return {"data": [{"id": "LLM_MODEL_NAME"}]}
    monkeypatch.setattr(doctor, "get_json", fake_get)
    monkeypatch.setattr(llm, "chat_json", lambda prompt, schema=None: {"ok": True})
    monkeypatch.setattr(embed, "embed", lambda texts, kind="doc", progress=None: np.ones((1, 4), dtype="float32"))
    monkeypatch.setattr(rerank, "rerank", lambda q, docs, n: [(0, 0.9), (1, 0.1)])
    collections = types.SimpleNamespace(collections=[types.SimpleNamespace(name="reco_voc_cases")])
    monkeypatch.setattr(store, "client", lambda: types.SimpleNamespace(get_collections=lambda: collections))
    return embed


def test_doctor_all_ok(healthy, capsys):
    assert doctor.run() is True
    out = capsys.readouterr().out
    assert "[ OK ] LLM server: vllm" in out and "dimension 4" in out and "all checks passed" in out
    assert "[FAIL]" not in out


def test_doctor_reports_failures_and_wrong_settings(healthy, cfg, monkeypatch, capsys):
    cfg["llm"].update(server="ollama", model="other")
    monkeypatch.setattr(healthy, "embed", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("embedding down")))
    assert doctor.run() is False
    out = capsys.readouterr().out
    assert "set llm.server: vllm" in out and "llm.model not in" in out
    assert "[FAIL] Embeddings: embedding down" in out and "fix the failed checks" in out


def test_doctor_detects_ollama(cfg, monkeypatch):
    monkeypatch.setattr(doctor, "get_json", lambda url, api_key="", timeout=10: {"models": [{"name": "qwen:latest"}]})
    assert doctor.detect_llm_server("http://llm") == [("ollama", ["qwen:latest"])]
