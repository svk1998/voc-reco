"""BM25 sparse vectors for Qdrant, computed locally (no model download).

Documents carry the BM25 term-frequency part; Qdrant adds IDF itself
(collection created with Modifier.IDF). Queries carry weight 1 per term.
"""
import hashlib
import re
from collections import Counter

TOKEN = re.compile(r"\w+", re.U)
STOP = set("""a an and are as at be been but by can could did do does for from had has have
how i if in into is it its me my no not of on or our so that the their them then there these
they this to too was we were what when where which while who why will with would you your
issue context impact trigger device feature""".split())


def tokens(text):
    return [t for t in TOKEN.findall((text or "").lower()) if len(t) > 1 and t not in STOP]


def term_id(token):
    return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


def avg_doc_len(texts):
    lengths = [len(tokens(t)) for t in texts]
    return max(1.0, sum(lengths) / max(1, len(lengths)))


def doc_vector(text, avgdl, k1=1.2, b=0.75):
    toks = tokens(text)
    dl = len(toks)
    weights = {}
    for tok, tf in Counter(toks).items():
        tid = term_id(tok)
        w = tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        weights[tid] = weights.get(tid, 0.0) + w          # hash collisions are summed
    ids = sorted(weights)
    return ids, [weights[i] for i in ids]


def query_vector(text):
    ids = sorted({term_id(t) for t in tokens(text)})
    return ids, [1.0] * len(ids)
