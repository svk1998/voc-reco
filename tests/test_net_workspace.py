"""HTTP retries and sessions; atomic cache writes."""
import threading

import pandas as pd
import pytest
import requests

from voc_reco.clients import net
from voc_reco.core import workspace as ws
from voc_reco.clients.net import ServiceError


class Resp:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self.payload, self.text = status, payload, text

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def fake(monkeypatch):
    def install(responses):
        s = FakeSession(responses)
        monkeypatch.setattr(net, "session", lambda: s)
        return s
    return install


def test_retries_network_errors_and_5xx_then_succeeds(fake):
    s = fake([requests.ConnectionError("down"), Resp(503, text="busy"), Resp(200, {"ok": 1})])
    sleeps = []
    assert net.request_json("POST", "http://x", json_body={"a": 1}, attempts=4, sleep=sleeps.append) == {"ok": 1}
    assert len(s.calls) == 3 and sleeps == [1, 2]


def test_no_sleep_after_the_last_attempt(fake):
    fake([Resp(500)] * 3)
    sleeps = []
    with pytest.raises(ServiceError, match="after 3 attempts"):
        net.request_json("POST", "http://x", attempts=3, sleep=sleeps.append)
    assert sleeps == [1, 2]


def test_429_is_retried(fake):
    s = fake([Resp(429, text="slow down"), Resp(200, {"ok": True})])
    assert net.request_json("GET", "http://x", attempts=2, sleep=lambda _: None) == {"ok": True}
    assert len(s.calls) == 2


def test_4xx_fails_at_once(fake):
    s = fake([Resp(400, text="unknown model"), Resp(200, {})])
    with pytest.raises(ServiceError, match="HTTP 400: unknown model"):
        net.request_json("POST", "http://x", attempts=4, sleep=lambda _: pytest.fail("must not retry"))
    assert len(s.calls) == 1


def test_invalid_json_is_a_service_error(fake):
    fake([Resp(200, ValueError("not json"))])
    with pytest.raises(ServiceError, match="invalid JSON"):
        net.request_json("GET", "http://x", attempts=1)


def test_post_and_get_helpers_send_auth(fake):
    s = fake([Resp(200, {"x": 1}), Resp(200, {"y": 2})])
    assert net.post_json("http://llm/v1", {"m": 1}, api_key="k") == {"x": 1}
    assert net.get_json("http://llm/models") == {"y": 2}
    (m1, _, kw1), (m2, _, kw2) = s.calls
    assert m1 == "POST" and kw1["json"] == {"m": 1} and kw1["headers"] == {"Authorization": "Bearer k"}
    assert m2 == "GET" and kw2["headers"] == {}


def test_one_session_per_thread():
    a = net.session()
    assert net.session() is a
    other = []
    t = threading.Thread(target=lambda: other.append(net.session()))
    t.start()
    t.join()
    assert other[0] is not a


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
