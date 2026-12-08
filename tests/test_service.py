"""REST API: contract, error mapping, time limit, concurrency cap, PII masking in logs."""
import threading
import time
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from voc_reco.app import service  # noqa: E402
from voc_reco.core.contracts import Cause, CustomerReply, Recommendation, RecommendationResult  # noqa: E402
from voc_reco.clients.llm import LLMError  # noqa: E402

BODY = {"voc_id": "42", "product": "Hub", "market": "KR",
        "voc_text": "Sensor offline, reach me at kim@example.com", "context": {"os": "Android"}}


class FakeReco:
    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.classifier = SimpleNamespace(tax=pd.DataFrame({"taxonomy_version": ["v1.2"]}), trained=None)
        self.playbook = pd.DataFrame({"x": [1, 2, 3]})
        self.started = threading.Event()

    def recommend(self, voc_text, product, market, context=None):
        self.started.set()
        if self.behaviour == "llm_down":
            raise LLMError("vLLM unreachable")
        if self.behaviour == "bug":
            raise KeyError("internal detail")
        if self.behaviour == "slow":
            time.sleep(0.6)
        return RecommendationResult(
            customer_reply=CustomerReply(text="Please re-pair the sensor.", needs_review=True,
                                         review_reasons=["auto-send is off"]),
            causes=[Cause(code="CAUSE_ZIGBEE", score=0.9, reason="r")],
            recommendations=[Recommendation(resolution_code="RES_REPAIR", title="Re-pair", steps=["Remove", "Add"])],
            confidence="high", latency_ms=12)


@pytest.fixture
def api(cfg, monkeypatch):
    logged = []
    monkeypatch.setattr(service.db, "insert_row", lambda table, row: logged.append((table, row)))

    def make(behaviour="ok", max_concurrent=2, timeout=5):
        cfg["service"].update(max_concurrent=max_concurrent, request_timeout_s=timeout)
        reco = FakeReco(behaviour)
        monkeypatch.setattr(service.Recommender, "from_config", classmethod(lambda cls, source=None: reco))
        service.state.clear()
        service.load()
        return TestClient(service.app), logged, reco
    yield make
    service.state.clear()


def test_health(api):
    client, _, _ = api()
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["taxonomy_version"] == "v1.2" and body["playbook_rows"] == 3
    assert body["max_concurrent"] == 2 and body["trained_classifier"] is None


def test_recommend_returns_contract_and_logs_masked_text(api):
    client, logged, _ = api()
    r = client.post("/recommend", json=BODY)
    assert r.status_code == 200
    body = r.json()
    assert body["voc_id"] == "42" and body["customer_reply"]["text"] == "Please re-pair the sensor."
    assert body["causes"][0]["code"] == "CAUSE_ZIGBEE" and body["recommendations"][0]["steps"] == ["Remove", "Add"]
    table, row = logged[0]
    assert table == "reco_predictions" and row["latency_ms"] == 12
    assert "kim@example.com" not in str(row) and "<EMAIL>" in row["request_json"]["voc_text"]


def test_prediction_logging_can_be_disabled_and_never_fails_the_request(api, cfg, monkeypatch):
    client, logged, _ = api()
    cfg["service"]["log_predictions"] = False
    assert client.post("/recommend", json=BODY).status_code == 200 and logged == []
    cfg["service"]["log_predictions"] = True
    monkeypatch.setattr(service.db, "insert_row", lambda *a: (_ for _ in ()).throw(OSError("db down")))
    assert client.post("/recommend", json=BODY).status_code == 200


@pytest.mark.parametrize("change", [{"voc_text": ""}, {"voc_text": "x" * 10_001}, {"product": ""}])
def test_invalid_requests_are_rejected(api, change):
    client, _, _ = api()
    assert client.post("/recommend", json={**BODY, **change}).status_code == 422


def test_model_server_failure_is_502(api):
    client, _, _ = api("llm_down")
    r = client.post("/recommend", json=BODY)
    assert r.status_code == 502 and "vLLM unreachable" in r.json()["detail"]


def test_unexpected_error_is_500_without_internals(api):
    client, _, _ = api("bug")
    r = client.post("/recommend", json=BODY)
    assert r.status_code == 500 and "internal detail" not in r.json()["detail"]


def test_slow_request_is_504(api):
    client, _, _ = api("slow", timeout=0.1)
    assert client.post("/recommend", json=BODY).status_code == 504


def test_busy_service_is_503(api):
    client, _, reco = api("slow", max_concurrent=1, timeout=5)
    first = {}
    t = threading.Thread(target=lambda: first.update(r=client.post("/recommend", json=BODY)))
    t.start()
    assert reco.started.wait(2)
    assert client.post("/recommend", json=BODY).status_code == 503
    t.join()
    assert first["r"].status_code == 200


def test_not_loaded_is_503(api):
    client, _, _ = api()
    service.state.pop("reco")
    assert client.post("/recommend", json=BODY).status_code == 503
    assert client.get("/health").json()["status"] == "loading"


def test_feedback_masks_free_text(api):
    client, logged, _ = api()
    r = client.post("/feedback", json={"voc_id": "42", "agent_action": "modify", "reply_action": "edited",
                                       "final_reply": "Call me on +82 10-1234-5678", "agent_comment": "ok"})
    assert r.json() == {"status": "saved"}
    table, row = logged[-1]
    assert table == "reco_feedback" and "<PHONE>" in row["final_reply"] and "1234" not in row["final_reply"]
    assert client.post("/feedback", json={"voc_id": "42", "agent_action": "maybe"}).status_code == 422


def test_reload(api):
    client, _, _ = api()
    assert client.post("/reload").json()["status"] == "ok"
