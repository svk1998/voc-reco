"""Qdrant collection for labeled VoC cases: dense vector + BM25 sparse vector + payload."""
import uuid
from functools import lru_cache

from voc_reco.config import CFG

DENSE, SPARSE = "dense", "bm25"
KEYWORD_FIELDS = ["voc_id", "product", "market", "cause_code", "resolution_code", "split", "device_type"]


@lru_cache
def client():
    from qdrant_client import QdrantClient
    c = CFG["qdrant"]
    return QdrantClient(url=c["url"], api_key=c.get("api_key") or None, timeout=60)


def collection():
    return CFG["qdrant"]["collection"]


def point_id(voc_id) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"voc:{voc_id}"))


def ensure_collection(dim, recreate=False):
    from qdrant_client import models
    q, name = client(), collection()
    if recreate and q.collection_exists(name):
        q.delete_collection(name)
    if not q.collection_exists(name):
        q.create_collection(
            name,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)})
        for field in KEYWORD_FIELDS:
            q.create_payload_index(name, field, field_schema=models.PayloadSchemaType.KEYWORD)


def upsert(rows):
    """rows: list of (voc_id, dense_vector, (sparse_ids, sparse_values), payload)."""
    from qdrant_client import models
    points = [models.PointStruct(
        id=point_id(voc_id),
        vector={DENSE: list(map(float, dense)),
                SPARSE: models.SparseVector(indices=list(ids), values=list(vals))},
        payload=payload) for voc_id, dense, (ids, vals), payload in rows]
    client().upsert(collection(), points=points, wait=True)


def make_filter(conds: dict, splits=None):
    from qdrant_client import models
    must = [models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in conds.items()]
    if splits:
        must.append(models.FieldCondition(key="split", match=models.MatchAny(any=list(splits))))
    return models.Filter(must=must) if must else None


def hybrid_search(dense, sparse, flt, k_dense, k_sparse, limit):
    """Dense + BM25 candidates fused with reciprocal rank fusion. Returns payload dicts."""
    from qdrant_client import models
    ids, vals = sparse
    prefetch = [models.Prefetch(query=list(map(float, dense)), using=DENSE, limit=k_dense, filter=flt)]
    if ids:
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=ids, values=vals),
                                        using=SPARSE, limit=k_sparse, filter=flt))
    res = client().query_points(collection(), prefetch=prefetch,
                                query=models.FusionQuery(fusion=models.Fusion.RRF),
                                limit=limit, with_payload=True)
    return [dict(p.payload, fusion_score=p.score) for p in res.points]


def best_dense_score(dense, flt=None) -> float:
    """Cosine similarity of the closest stored VoC (novelty signal)."""
    res = client().query_points(collection(), query=list(map(float, dense)), using=DENSE,
                                query_filter=flt, limit=1, with_payload=False)
    return float(res.points[0].score) if res.points else 0.0
