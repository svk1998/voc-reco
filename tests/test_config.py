"""Result contract, master-table column checks, config validation."""
from pathlib import Path

import pytest
import yaml

from voc_reco import config

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


def example():
    with open(EXAMPLE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_example_config_is_valid():
    assert config.validate(example()) == []


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["llm"].update(server="openai"), "llm.server"),
    (lambda c: c["source"]["columns"].pop("voc_text"), "source.columns.voc_text"),
    (lambda c: c["source"].update(query="", file=""), "source: set source.query"),
    (lambda c: c["source"]["columns"].update(created_at="", year=""), "set created_at or year"),
    (lambda c: c["retrieval"].update(k_final=50), "k_final: must not exceed"),
    (lambda c: c["split"].update(test_from="2026/09/01"), "split.test_from"),
    (lambda c: c["split"].update(valid_frac=0.6, test_frac=0.5), "valid_frac + test_frac"),
    (lambda c: c["classify"].update(unknown_conf="high"), "classify.unknown_conf"),
    (lambda c: c["classify"].update(w_llm=True), "classify.w_llm"),
    (lambda c: c["reranker"].pop("model"), "reranker.model"),
    (lambda c: c["playbook"]["year_weight"].update({2024: "half"}), "playbook.year_weight.2024"),
    (lambda c: c["compare"]["old_rag"].update(url="http://old", answer_path=None), "compare.old_rag.answer_path"),
    (lambda c: c["service"].update(max_concurrent=0), "service.max_concurrent"),
    (lambda c: c["llm"].update(json_mode="xml"), "llm.json_mode"),
])
def test_problems_are_reported(mutate, message):
    c = example()
    mutate(c)
    assert any(message in p for p in config.validate(c)), config.validate(c)


def test_disabled_reranker_needs_no_host():
    c = example()
    c["reranker"] = {"enabled": False}
    assert config.validate(c) == []


def test_validate_rejects_non_mapping():
    assert config.validate(["not", "a", "mapping"]) == ["config: expected a mapping at the top level"]


def test_load_expands_env_and_lists_all_problems(tmp_path, monkeypatch):
    c = example()
    c["mysql"]["url"] = "mysql+pymysql://u:${VOC_TEST_PW}@h:3306/db"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(c), encoding="utf-8")
    monkeypatch.setenv("VOC_TEST_PW", "s3cret")
    assert "s3cret" in config.load(path)["mysql"]["url"]

    c["llm"]["server"] = "x"
    c["embedding"]["model"] = ""
    path.write_text(yaml.safe_dump(c), encoding="utf-8")
    with pytest.raises(config.ConfigError) as err:
        config.load(path)
    assert "2 problem(s)" in str(err.value) and "llm.server" in str(err.value) and "embedding.model" in str(err.value)


def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="config.example.yaml"):
        config.load(tmp_path / "nope.yaml")
