"""POST with retries for the LLM, embedding and reranker servers."""
import time

import requests


class ServiceError(RuntimeError):
    pass


def post_json(url, body, api_key="", timeout=300, attempts=4):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    last = None
    for attempt in range(attempts):
        try:
            r = requests.post(url, json=body, headers=headers, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
            elif r.status_code >= 400:
                # our request is wrong (bad model name, bad schema...): retrying won't help
                raise ServiceError(f"{url} -> HTTP {r.status_code}: {r.text[:500]}")
            else:
                return r.json()
        except requests.RequestException as e:
            last = str(e)
        time.sleep(2 ** attempt)
    raise ServiceError(f"{url} failed after {attempts} attempts: {last}")


def get_json(url, api_key="", timeout=10):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json()
