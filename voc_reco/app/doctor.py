"""Check every dependency before running the pipeline: LLM, embeddings, reranker, Qdrant, MySQL."""
from voc_reco.config import CFG
from voc_reco.clients.net import get_json


def _check(name, fn):
    try:
        print(f"[ OK ] {name}: {fn()}")
        return True
    except Exception as e:                       # report and continue with the next check
        print(f"[FAIL] {name}: {e}")
        return False


def detect_llm_server(base):
    """Ollama answers /api/tags, vLLM answers /v1/models."""
    found = []
    try:
        tags = get_json(f"{base}/api/tags")
        found.append(("ollama", [m["name"] for m in tags.get("models", [])]))
    except Exception:
        pass
    try:
        models = get_json(f"{base}/v1/models", CFG["llm"].get("api_key", ""))
        if not found:
            found.append(("vllm", [m["id"] for m in models.get("data", [])]))
    except Exception:
        pass
    return found


def run():
    ok = True
    base = CFG["llm"]["base_url"].rstrip("/")

    def llm_server():
        found = detect_llm_server(base)
        if not found:
            raise RuntimeError(f"no Ollama or vLLM answer at {base}")
        server, models = found[0]
        note = "" if server == CFG["llm"]["server"] else f"  <-- set llm.server: {server} in config.yaml"
        missing = "" if CFG["llm"]["model"] in models else f"  <-- llm.model not in {models}"
        return f"{server} with models {models}{note}{missing}"

    def llm_json():
        from voc_reco.clients.llm import chat_json
        out = chat_json('Reply with the JSON object {"ok": true, "model": "<your name>"}.',
                        schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"},
                                                                                    "model": {"type": "string"}}})
        return out

    def embedding():
        from voc_reco.clients.embed import embed
        v = embed(["Hub offline after firmware update"], progress=False)
        return f"dimension {v.shape[1]}"

    def reranker():
        from voc_reco.clients.rerank import rerank
        return rerank("zigbee sensor offline", ["Zigbee motion sensor shows offline", "TV remote not pairing"], 2)

    def qdrant():
        from voc_reco.clients import store
        names = [c.name for c in store.client().get_collections().collections]
        return f"collections {names}" + ("" if store.collection() in names else f" ({store.collection()} not created yet)")

    def mysql():
        from voc_reco.clients import db
        n = db.read_sql(f"SELECT COUNT(*) AS n FROM ({CFG['source']['query']}) t")["n"].iloc[0]
        return f"source query returns {n} rows"

    ok &= _check("LLM server", llm_server)
    ok &= _check("LLM JSON reply", llm_json)
    ok &= _check("Embeddings", embedding)
    if CFG["reranker"].get("enabled", True):
        ok &= _check("Reranker", reranker)
    ok &= _check("Qdrant", qdrant)
    if not CFG["source"].get("file"):
        ok &= _check("MySQL source", mysql)

    def trained_classifier():
        from voc_reco.online.trained_model import model_path
        files = {scope: model_path(scope).exists() for scope in ("train", "all")}
        if not any(files.values()):
            raise RuntimeError("enabled but not trained; run `train-classifier` (and `--all` for the service)")
        return ", ".join(f"cause_clf_{s}.joblib {'present' if e else 'missing'}" for s, e in files.items())

    cmp = CFG.get("compare") or {}
    sample = {"voc_text": "My Zigbee motion sensor shows offline since the hub update", "voc_id": "doctor",
              "product": "hub", "market": "kr", "created_at": "", "top_k": 5, "summary": ""}

    def old_rag():
        from voc_reco.evaluation.compare import OldRagClient
        answer, seconds = OldRagClient(cmp["old_rag"]).recommend(sample)
        if not answer.strip():
            raise RuntimeError("empty answer: check compare.old_rag.body and answer_path")
        return f"{seconds:.1f}s, answer starts {answer[:100]!r}"

    def old_search():
        from voc_reco.evaluation.compare import call_endpoint, get_path
        c = cmp["old_search"]
        reply, seconds = call_endpoint(c, sample)
        hits = get_path(reply, c.get("hits_path", ""))
        if not isinstance(hits, list) or not hits:
            raise RuntimeError(f"no hit list at hits_path={c.get('hits_path')!r}; reply keys: "
                               f"{list(reply) if isinstance(reply, dict) else type(reply).__name__}")
        first = hits[0]
        found = {f: get_path(first, c.get(f)) is not None for f in ("id_field", "text_field", "score_field") if c.get(f)}
        return f"{seconds:.1f}s, {len(hits)} hits, fields found in first hit: {found}"

    if (cmp.get("old_rag") or {}).get("url"):
        ok &= _check("Old RAG endpoint (compare)", old_rag)
    if (cmp.get("old_search") or {}).get("url"):
        ok &= _check("Old VoC search endpoint (compare)", old_search)

    if (CFG.get("trained_classifier") or {}).get("enabled"):
        ok &= _check("Trained classifier (optional)", trained_classifier)
    else:
        print("[ -- ] Trained classifier: disabled (optional)")
    print("\nall checks passed" if ok else "\nfix the failed checks before running the pipeline")
    return ok
