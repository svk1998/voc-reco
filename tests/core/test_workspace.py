"""HTTP retries and sessions; atomic cache writes."""

import pandas as pd
import pytest

from voc_reco.core import workspace as ws


def test_atomic_write_keeps_the_old_file_when_writing_fails(cfg, monkeypatch):
    pytest.importorskip("pyarrow")
    ws.write(pd.DataFrame({"a": [1]}), "cache.parquet")

    def broken(self, path, **kw):
        open(path, "w").write("half written")
        raise OSError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    with pytest.raises(OSError):
        ws.write(pd.DataFrame({"a": [2]}), "cache.parquet")
    monkeypatch.undo()
    assert ws.read("cache.parquet")["a"].tolist() == [1]
    assert not [p for p in ws.work_dir().iterdir() if ".tmp" in p.name]


def test_atomic_write_excel(cfg):
    pytest.importorskip("openpyxl")
    ws.write(pd.DataFrame({"a": [1, 2]}), "sheet.xlsx")
    assert ws.read("sheet.xlsx")["a"].tolist() == [1, 2]
    assert not [p for p in ws.work_dir().iterdir() if ".tmp" in p.name]
