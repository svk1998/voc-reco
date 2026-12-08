"""Phase 2a: cluster distinct cause / resolution texts."""
import logging

import numpy as np

from voc_reco.clients.embed import embed
from voc_reco.config import CFG
from voc_reco.core import workspace as ws

log = logging.getLogger(__name__)

SIZES = [5, 8, 12, 20, 30]
REATTACH = 0.75          # noise point joins the nearest cluster if cosine >= this


def reduce(vecs):
    try:
        import umap
        return umap.UMAP(n_components=10, n_neighbors=15, min_dist=0.0,
                         metric="cosine", random_state=42).fit_transform(vecs)
    except ImportError:
        from sklearn.decomposition import PCA
        log.warning("umap-learn not installed; using PCA")
        return PCA(n_components=min(20, vecs.shape[1], len(vecs) - 1), random_state=42).fit_transform(vecs)


def pick_size(results, lo, hi):
    """results: [(size, n_clusters, noise_share)]. Prefer a count inside [lo, hi], then least noise."""
    def penalty(k):
        return 0 if lo <= k <= hi else min(abs(k - lo), abs(k - hi)) / lo
    return min(results, key=lambda r: (penalty(r[1]), r[2]))[0]


def reattach_noise(vecs, labels, threshold=REATTACH):
    labels = labels.copy()
    ids = sorted(set(labels) - {-1})
    if not ids:
        return labels
    cents = np.stack([vecs[labels == c].mean(0) for c in ids])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True)
    for i in np.where(labels == -1)[0]:
        sims = cents @ vecs[i]
        if sims.max() >= threshold:
            labels[i] = ids[int(sims.argmax())]
    return labels


def run(field, min_size=None):
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering

    df = ws.read(ws.CLEAN)
    uniq = df[f"{field}_clean"].str.lower().value_counts().rename_axis("text").reset_index(name="n")
    log.info("%s: %d distinct texts", field, len(uniq))
    vecs = embed(uniq["text"].tolist())

    if len(uniq) < 300:
        # small data: plain hierarchical clustering on cosine distance
        labels = AgglomerativeClustering(n_clusters=None, distance_threshold=0.35,
                                         metric="cosine", linkage="average").fit_predict(vecs)
    else:
        reduced = reduce(vecs)
        lo, hi = CFG["taxonomy"]["target_clusters"]
        results, by_size = [], {}
        for size in ([min_size] if min_size else SIZES):
            lab = HDBSCAN(min_cluster_size=size, min_samples=3).fit_predict(reduced)
            by_size[size] = lab
            results.append((size, int(lab.max() + 1), float(np.mean(lab == -1))))
            log.info("min_cluster_size=%d: clusters=%d noise=%.0f%%", size, results[-1][1], 100 * results[-1][2])
        chosen = pick_size(results, lo, hi)
        log.info("chosen min_cluster_size=%d (rerun with --min-size to override)", chosen)
        labels = reattach_noise(vecs, by_size[chosen])

    uniq["cluster"] = labels
    ws.write(uniq, ws.clusters_file(field))
    np.save(ws.wpath(f"{field}_clusters.npy"), vecs)
    log.info("clusters: %d | unassigned texts: %d", uniq.loc[uniq.cluster >= 0, "cluster"].nunique(),
             int((uniq["cluster"] == -1).sum()))
    return uniq
