import copy
from pathlib import Path

import pytest
import yaml

from voc_reco import config

EXAMPLE = Path(__file__).resolve().parents[1] / "config.example.yaml"


@pytest.fixture(autouse=True)
def cfg(tmp_path):
    """Every test runs on config.example.yaml with work_dir in a temp folder."""
    with open(EXAMPLE, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c["work_dir"] = str(tmp_path / "work")
    c["extract"]["near_dup_threshold"] = None
    c["llm"]["concurrency"] = 1
    config.set_config(copy.deepcopy(c))
    yield config.get()
    config.set_config(None)
