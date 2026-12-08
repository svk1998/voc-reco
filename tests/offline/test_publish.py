"""MySQL access and publish, run against SQLite; the service loading from the database."""
import json

import pandas as pd
import pytest

pytest.importorskip("sqlalchemy")
pytest.importorskip("pyarrow")
pytest.importorskip("openpyxl")

from sqlalchemy import text  # noqa: E402

from voc_reco.clients import db  # noqa: E402
from voc_reco.core import workspace as ws  # noqa: E402
from voc_reco.core.playbook import build  # noqa: E402
from voc_reco.offline import publish  # noqa: E402

# SQLite stand-ins for sql/schema.sql (MySQL syntax): same tables and columns.
DDL = [
    """CREATE TABLE reco_taxonomy (kind TEXT, code TEXT, category TEXT, name TEXT, definition TEXT,
       include_text TEXT, exclude_text TEXT, standard_steps TEXT, customer_steps TEXT, owner_team TEXT,
       n_rows INTEGER, taxonomy_version TEXT)""",
    """CREATE TABLE reco_playbook (id INTEGER PRIMARY KEY AUTOINCREMENT, level TEXT, cause_code TEXT, product TEXT,
       market TEXT, resolution TEXT, weighted_n REAL, n INTEGER, support REAL, share REAL, last_seen_year INTEGER,
       example_ids TEXT, taxonomy_version TEXT)""",
    """CREATE TABLE reco_voc (voc_id TEXT PRIMARY KEY, created_at TEXT, year INTEGER, product TEXT, market TEXT,
       device_type TEXT, app_version TEXT, os TEXT, model TEXT, voc_summary TEXT, cause_code TEXT,
       cause_label_conf REAL, resolution_code TEXT, resolution_code_2 TEXT, resolution_label_conf REAL,
       dup_group TEXT, split TEXT, taxonomy_version TEXT)""",
    "CREATE TABLE reco_customer_steps (resolution_code TEXT, product TEXT, customer_steps TEXT)",
    """CREATE TABLE reco_predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, voc_id TEXT, mode TEXT,
       request_json TEXT, response_json TEXT, latency_ms INTEGER)""",
]


@pytest.fixture
def sqlite(cfg, tmp_path):
    cfg["mysql"]["url"] = f"sqlite:///{(tmp_path / 'reco.db').as_posix()}"
    db.engine.cache_clear()
    with db.engine().begin() as conn:
        for ddl in DDL:
            conn.execute(text(ddl))
    yield
    db.engine().dispose()
    db.engine.cache_clear()


def write_work_files():
    for field, codes in (("cause", ["CAUSE_ZIGBEE", "CAUSE_UNKNOWN", "CAUSE_OTHER"]),
                         ("resolution", ["RES_REPAIR", "RES_OTHER"])):
        ws.write(pd.DataFrame({"code": codes, "category": "X", "name": codes, "definition": codes,
                               "include": "", "exclude": "", "standard_steps": "", "owner_team": "",
                               "customer_steps": ["Remove it > Add it again", ""] if field == "resolution" else "",
                               "n_rows": 1, "taxonomy_version": "v1.0"}), ws.taxonomy_file(field))
    master = pd.DataFrame([{"voc_id": f"V{i}", "year": 2026, "product": "hub", "market": "kr", "voc_summary": "s",
                            "cause_code": "CAUSE_ZIGBEE", "cause_label_conf": 0.9, "resolution_code": "RES_REPAIR",
                            "resolution_code_2": None, "resolution_label_conf": 0.9, "dup_group": f"V{i}",
                            "split": "train", "taxonomy_version": "v1.0", "device_type": "Smart Hub"}
                           for i in range(12)])
    ws.write(master, ws.MASTER)
    ws.write(build(master).assign(taxonomy_version="v1.0"), ws.PLAYBOOK)
    ws.write(pd.DataFrame({"resolution_code": ["RES_REPAIR"], "product": ["hub"],
                           "customer_steps": ["Hold the hub button for 10 seconds"]}), "customer_steps.xlsx")


def count(table):
    return int(db.read_sql(f"SELECT COUNT(*) AS n FROM {table}")["n"].iloc[0])


def test_insert_row_stores_json_and_read_sql_takes_params(sqlite):
    db.insert_row("reco_predictions", {"voc_id": "1", "mode": "shadow", "request_json": {"a": 1},
                                       "response_json": {"b": [1, 2]}, "latency_ms": 5})
    row = db.read_sql("SELECT * FROM reco_predictions WHERE voc_id = :v", {"v": "1"}).iloc[0]
    assert json.loads(row["request_json"]) == {"a": 1} and json.loads(row["response_json"]) == {"b": [1, 2]}


def test_replace_rows_with_and_without_filter(sqlite):
    df = pd.DataFrame({"resolution_code": ["R1", "R2"], "product": ["", "tv"], "customer_steps": ["a", "b"]})
    db.replace_rows("reco_customer_steps", df)
    db.replace_rows("reco_customer_steps", df.iloc[:1], "WHERE product = :p", {"p": ""})
    assert count("reco_customer_steps") == 2
    db.replace_rows("reco_customer_steps", df.iloc[0:0])
    assert count("reco_customer_steps") == 0


def test_publish_is_idempotent(sqlite):
    write_work_files()
    publish.run()
    publish.run()
    assert count("reco_taxonomy") == 5 and count("reco_voc") == 12 and count("reco_customer_steps") == 1
    assert count("reco_playbook") == len(ws.read(ws.PLAYBOOK))
    tax = db.read_sql("SELECT * FROM reco_taxonomy WHERE kind = 'resolution'")
    assert set(tax["code"]) == {"RES_REPAIR", "RES_OTHER"} and set(tax["taxonomy_version"]) == {"v1.0"}


def test_service_loads_everything_from_the_database(sqlite, cfg):
    from voc_reco.online.recommender import Recommender
    write_work_files()
    publish.run()
    reco = Recommender.from_config(source="mysql")
    assert set(reco.classifier.tax["code"]) == {"CAUSE_ZIGBEE", "CAUSE_UNKNOWN", "CAUSE_OTHER"}
    assert len(reco.playbook) == count("reco_playbook")
    assert reco.steps_for("RES_REPAIR", "hub") == "Hold the hub button for 10 seconds"
    assert reco.steps_for("RES_REPAIR", "tv") == "Remove it > Add it again"


def test_missing_steps_table_is_not_fatal(sqlite):
    from voc_reco.core import customer_steps
    with db.engine().begin() as conn:
        conn.execute(text("DROP TABLE reco_customer_steps"))
    assert customer_steps.load("mysql") == {}
