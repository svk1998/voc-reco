"""HTTP with retries for the LLM, embedding, reranker and existing-system endpoints.

One requests.Session per thread (connection reuse; sessions are not shared across threads).
Retries only network errors, 429 and 5xx, with exponential backoff between attempts; any other
4xx is a request error and fails at once.
"""
import threading
import time

import requests

_local = threading.local()


class ServiceError(RuntimeError):
    pass


def session() -> requests.Session:
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def request_json(method, url, json_body=None, params=None, headers=None, timeout=300, attempts=4, sleep=time.sleep):
    last = None
    for attempt in range(attempts):
        try:
            r = session().request(method, url, json=json_body, params=params, headers=headers or {}, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
            elif r.status_code >= 400:
                # our request is wrong (bad model name, bad schema...): retrying won't help
                raise ServiceError(f"{url} -> HTTP {r.status_code}: {r.text[:500]}")
            else:
                return r.json()
        except requests.RequestException as e:
            last = str(e)
        except ValueError as e:                          # 2xx without valid JSON
            raise ServiceError(f"{url} returned invalid JSON: {e}") from e
        if attempt < attempts - 1:
            sleep(2 ** attempt)
    raise ServiceError(f"{url} failed after {attempts} attempts: {last}")


def _auth(api_key):
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def post_json(url, body, api_key="", timeout=300, attempts=4):
    return request_json("POST", url, json_body=body, headers=_auth(api_key), timeout=timeout, attempts=attempts)


def get_json(url, api_key="", timeout=10):
    return request_json("GET", url, headers=_auth(api_key), timeout=timeout, attempts=1)
