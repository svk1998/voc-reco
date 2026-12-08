"""CLI dispatch, doctor checks, and every prompt template formatting cleanly."""
import sys
import types

import pytest
import yaml

from voc_reco import config
from voc_reco.app import cli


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
