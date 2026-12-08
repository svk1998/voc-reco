"""Head-to-head comparison on the same held-out VoCs:

  A  Old RAG                 your current recommendation endpoint, called per VoC; its answer as-is
  B  Old RAG + Playbook      your current VoC search endpoint as retriever -> classifier -> playbook -> reply
  C  Revised RAG + Playbook  new Qdrant hybrid search + reranker -> classifier -> playbook -> reply
  B1 product + market majority (no text), as a floor

Scored by resolution codes (hit@k against the codes of the resolution support sent) and by the Qwen
judge (reply text against the resolution text support sent). Paired McNemar tests and bootstrap 95%
intervals show which differences are real. Output: work/eval/compare_<split>_<time>/report.md + rows.xlsx.
"""
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from tqdm import tqdm

from . import taxonomy as tx
from . import workspace as ws
from .config import CFG
from .judge import judge_one, summarize_verdicts, candidate_text
from .net import ServiceError
from .text import clean_text, context_fields

log = logging.getLogger(__name__)
NAMES = {"A": "Old RAG", "B": "Old RAG + Playbook", "C": "Revised RAG + Playbook", "B1": "Product + market majority"}


# ---------- calling your existing endpoints ----------

class _Keep(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def fill(template, values):
    """Put request values into a body template. "{top_k}" alone keeps the value's type."""
    if isinstance(template, dict):
        return {k: fill(v, values) for k, v in template.items()}
    if isinstance(template, list):
        return [fill(v, values) for v in template]
    if isinstance(template, str):
        whole = re.fullmatch(r"\{(\w+)\}", template)
        if whole and whole.group(1) in values:
            return values[whole.group(1)]
        return template.format_map(_Keep(values))
    return template


def get_path(obj, path):
    """Dotted path into JSON: "data.answer", "results.0.text"; "" = the whole reply."""
    for part in [p for p in str(path or "").split(".") if p]:
        if isinstance(obj, list):
            try:
                obj = obj[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(obj, dict):
            obj = obj.get(part)
        else:
            return None
        if obj is None:
            return None
    return obj


def call_endpoint(c, values):
    """Returns (json reply, seconds)."""
    body = fill(c.get("body") or {}, values)
    headers = c.get("headers") or {}
    timeout = c.get("timeout_s", 60)
    t0, last = time.time(), None
    for attempt in range(3):
        try:
            if str(c.get("method", "POST")).upper() == "GET":
                r = requests.get(c["url"], params=body, headers=headers, timeout=timeout)
            else:
                r = requests.post(c["url"], json=body, headers=headers, timeout=timeout)
            r.raise_for_status()
            return r.json(), time.time() - t0
        except requests.RequestException as e:
            last = e
            time.sleep(2 ** attempt)
    raise ServiceError(f"{c['url']} failed: {last}")


class OldRagClient:
    def __init__(self, c):
        self.c = c

    def recommend(self, values):
        reply, seconds = call_endpoint(self.c, values)
        answer = get_path(reply, self.c.get("answer_path", ""))
        if isinstance(answer, (dict, list)):
            answer = json.dumps(answer, ensure_ascii=False)
        return str(answer or ""), seconds


class OldSearchRetriever:
    """Your current VoC search endpoint behind the same interface as online.Retriever.

    Hits are joined to voc_master by id (or by cleaned text) to get their labels. Only rows in `splits`
    are kept, so the query VoC and other held-out rows can never be neighbours.
    """

    def __init__(self, c, master, splits=("train",)):
        self.c = c
        m = master[master["split"].isin(splits)] if splits else master
        m = m.drop_duplicates("voc_id")
        self.by_id = m.set_index("voc_id")
        self.by_text = dict(zip(m["voc_clean"].str.lower(), m["voc_id"]))
        self.stats = {"queries": 0, "hits": 0, "matched": 0}
        self._lock = threading.Lock()

    def _match(self, hit):
        if self.c.get("id_field"):
            vid = get_path(hit, self.c["id_field"])
            if vid is not None and str(vid) in self.by_id.index:
                return str(vid)
        text = get_path(hit, self.c.get("text_field", "")) if self.c.get("text_field") else None
        return self.by_text.get(clean_text(text).lower()) if isinstance(text, str) else None

    def search(self, summary, voc_clean, product, market, k_final=None):
        k = k_final or CFG["retrieval"]["k_final"]
        reply, _ = call_endpoint(self.c, {"voc_text": voc_clean, "summary": summary, "product": product,
                                          "market": market, "top_k": k * 3})
        hits = get_path(reply, self.c.get("hits_path", "")) or []
        rows = []
        for hit in hits:
            vid = self._match(hit)
            if vid is None:
                continue
            r = self.by_id.loc[vid]
            score = get_path(hit, self.c.get("score_field", "")) if self.c.get("score_field") else None
            rows.append({"voc_id": vid, "cause_code": r["cause_code"], "resolution_code": r["resolution_code"],
                         "voc_summary": r["voc_summary"] if isinstance(r.get("voc_summary"), str) else str(r["voc_clean"])[:300],
                         "score": float(score) if isinstance(score, (int, float)) else 1.0 / (len(rows) + 1)})
            if len(rows) >= k:
                break
        with self._lock:
            self.stats["queries"] += 1
            self.stats["hits"] += len(hits)
            self.stats["matched"] += len(rows)
        best = rows[0]["score"] if rows and self.c.get("score_is_cosine") else 1.0   # 1.0 = no novelty signal
        cols = ["voc_id", "cause_code", "resolution_code", "voc_summary", "score"]
        return pd.DataFrame(rows, columns=cols), best


# ---------- statistics ----------

def bootstrap_ci(values, n_boot=2000, seed=0):
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))], dtype=float)
    if len(v) == 0:
        return None, None, None
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def mcnemar(a, b):
    """Paired test on two boolean arrays over the same rows. Returns (b_only, a_only, p_value)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    b_only, a_only = int((b & ~a).sum()), int((a & ~b).sum())
    p = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return b_only, a_only, float(p)


def hits(codes, gold, k):
    return bool(set((codes or [])[:k]) & gold)


# ---------- run ----------

def build_variants(master, pb, cause_tax, res_tax, trained):
    from .customer_steps import load as load_steps
    from .online.recommender import Recommender
    from .online.retriever import Retriever
    c = CFG.get("compare") or {}
    steps = load_steps("work")
    variants = {}
    if (c.get("old_rag") or {}).get("url"):
        variants["A"] = OldRagClient(c["old_rag"])
    if (c.get("old_search") or {}).get("url"):
        variants["B"] = Recommender(cause_tax, res_tax, pb, OldSearchRetriever(c["old_search"], master),
                                    trained=trained, customer_steps=steps)
    variants["C"] = Recommender(cause_tax, res_tax, pb, Retriever(splits=("train",)), trained=trained,
                                customer_steps=steps)
    return variants


def run(split="test", n=300, judge=True, variants=None, llm_fn=None, label_fn=None, embed_fn=None):
    from .llm import chat_json
    from .offline import playbook as pbk
    from .offline.label import label_texts
    from .trained import load_for
    llm_fn = llm_fn or chat_json
    label_fn = label_fn or label_texts
    if embed_fn is None:
        from .embed import embed as embed_fn

    m = ws.read(ws.MASTER)
    train = m[m["split"] == "train"]
    pb = pbk.build(train)
    cause_tax, res_tax = tx.load("cause"), tx.load("resolution")
    variants = variants or build_variants(m, pb, cause_tax, res_tax, load_for("evaluate"))
    baseline = pbk.product_market_baseline(train)
    rows = m[(m["split"] == split) & m["voc_clean"].notna() & m["resolution_code"].notna()
             & (m["resolution_code"] != tx.NEEDS_REVIEW)]
    rows = rows.sample(min(n, len(rows)), random_state=4)
    log.info("comparing %s on %d %s VoCs", ", ".join(NAMES[v] for v in variants), len(rows), split)

    def one(r):
        gold = {x for x in (r["resolution_code"], r.get("resolution_code_2")) if isinstance(x, str) and x != tx.NEEDS_REVIEW}
        ctx = {k: r.get(k) for k in context_fields() if r.get(k)}
        out = {"voc_id": r["voc_id"], "product": r["product"], "market": r["market"], "voc": r["voc_clean"],
               "reference": r["resolution_clean"], "gold_res": sorted(gold), "gold_cause": r.get("cause_code"),
               "B1_codes": baseline(r["product"], r["market"])}
        for name, v in variants.items():
            try:
                if name == "A":
                    values = {"voc_text": r["voc_text"], "voc_id": r["voc_id"], "product": r["product"],
                              "market": r["market"], "created_at": str(r.get("created_at") or ""),
                              "top_k": CFG["retrieval"]["k_final"], "summary": ""}
                    out["A_text"], out["A_latency"] = v.recommend(values)
                    continue
                t0 = time.time()
                res = v.recommend(r["voc_text"], r["product"], r["market"], ctx)
                out[f"{name}_latency"] = time.time() - t0
                out[f"{name}_codes"] = [x["resolution_code"] for x in res["recommendations"]]
                out[f"{name}_causes"] = [x["code"] for x in res["causes"]]
                out[f"{name}_retrieved_causes"] = [x["cause_code"] for x in res.get("retrieved", [])]
                out[f"{name}_text"] = candidate_text(res)[0]
                out[f"{name}_confidence"] = res["confidence"]
            except Exception as e:                       # a failure counts as a miss and is reported
                out[f"{name}_error"] = str(e)[:300]
        return out

    workers = CFG["llm"].get("concurrency", 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        df = pd.DataFrame(list(tqdm(pool.map(one, rows.to_dict("records")), total=len(rows), desc="compare")))

    if "A" in variants:
        answers = df["A_text"].fillna("").astype(str).tolist() if "A_text" in df else [""] * len(df)
        filled = [i for i, a in enumerate(answers) if a.strip()]
        labels = dict(zip(filled, label_fn([answers[i] for i in filled], "resolution", res_tax))) if filled else {}
        df["A_codes"] = [[c for c in (labels[i]["code"], labels[i]["code_2"]) if c and c != tx.NEEDS_REVIEW]
                         if i in labels else [] for i in range(len(df))]
        sims = (np.asarray(embed_fn(answers)) * np.asarray(embed_fn(df["reference"].fillna("").tolist()))).sum(axis=1)
        df["A_leak_suspect"] = [bool(a.strip()) and s >= CFG["compare"].get("leak_similarity", 0.95)
                                for a, s in zip(answers, sims)]

    names = [v for v in ("A", "B", "C") if v in variants]
    if judge:
        jobs = [(i, v) for v in names if f"{v}_text" in df
                for i in range(len(df)) if isinstance(df.at[i, f"{v}_text"], str)]
        for v in names:
            for key in ("fix_match", "valid_alternative", "score", "reason", "unsafe"):
                df[f"{v}_{key}"] = None

        def judge_job(job):
            i, v = job
            return i, v, judge_one(df.at[i, "voc"], df.at[i, "reference"], df.at[i, f"{v}_text"],
                                   df.at[i, "product"], df.at[i, "market"], llm_fn)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, v, verdict in tqdm(pool.map(judge_job, jobs), total=len(jobs), desc="judge"):
                for key in ("fix_match", "valid_alternative", "score", "reason"):
                    df.at[i, f"{v}_{key}"] = verdict[key]
                df.at[i, f"{v}_unsafe"] = "; ".join(verdict["unsafe"])

    return report(df, names, split, variants)


def _metrics(df, v, subset=None):
    d = df if subset is None else df[subset]
    gold = [set(g) for g in d["gold_res"]]
    codes = d[f"{v}_codes"] if f"{v}_codes" in d else pd.Series([[]] * len(d), index=d.index)
    codes = [c if isinstance(c, list) else [] for c in codes]
    m = {"rows": len(d)}
    for k in (1, 2, 3):
        m[f"hit@{k}"] = bootstrap_ci([hits(c, g, k) for c, g in zip(codes, gold)])
    if v == "A":
        m["hit@3"] = (None, None, None)                  # the old answer maps to at most 2 codes
    if f"{v}_causes" in d:
        cause_rows = d[~d["gold_cause"].isin(tx.SKIP_CAUSES)]
        causes = [c if isinstance(c, list) else [] for c in cause_rows[f"{v}_causes"]]
        m["cause_top1"] = bootstrap_ci([bool(c) and c[0] == g for c, g in zip(causes, cause_rows["gold_cause"])])
        m["cause_top3"] = bootstrap_ci([g in c[:3] for c, g in zip(causes, cause_rows["gold_cause"])])
        retrieved = [c if isinstance(c, list) else [] for c in cause_rows[f"{v}_retrieved_causes"]]
        m["retrieval_recall@15"] = bootstrap_ci([g in c for c, g in zip(retrieved, cause_rows["gold_cause"])])
    if f"{v}_fix_match" in d:
        verdicts = d[[f"{v}_fix_match", f"{v}_valid_alternative", f"{v}_unsafe", f"{v}_score"]].copy()
        verdicts.columns = ["fix_match", "valid_alternative", "unsafe", "score"]
        verdicts["unsafe"] = verdicts["unsafe"].fillna("")
        m["judge"] = summarize_verdicts(verdicts)
    lat = d[f"{v}_latency"].dropna() if f"{v}_latency" in d else pd.Series(dtype=float)
    m["latency_median_s"] = float(lat.median()) if len(lat) else None
    m["latency_p95_s"] = float(lat.quantile(0.95)) if len(lat) else None
    m["errors"] = int(d[f"{v}_error"].notna().sum()) if f"{v}_error" in d else 0
    return m


def _fmt(ci):
    if not ci or ci[0] is None:
        return "n/a"
    mean, lo, hi = ci
    return f"{mean:.1%} ({lo:.1%}–{hi:.1%})"


def _pct(x):
    return "n/a" if x is None else f"{x:.1%}"


def report(df, names, split, variants):
    folder = ws.wpath(f"eval/compare_{split}_{datetime.now():%Y%m%d_%H%M}")
    folder.mkdir(parents=True, exist_ok=True)
    metrics = {v: _metrics(df, v) for v in names}
    df["B1_codes"] = df["B1_codes"].apply(list)
    metrics["B1"] = {"rows": len(df), **{f"hit@{k}": bootstrap_ci([hits(c, set(g), k) for c, g in zip(df["B1_codes"], df["gold_res"])])
                                        for k in (1, 2, 3)}}
    if "A" in names:
        clean = ~df["A_leak_suspect"]
        metrics["A_without_leak_suspects"] = _metrics(df, "A", clean)

    def hit_array(v, k, subset=None):
        d = df if subset is None else df[subset]
        return [hits(c if isinstance(c, list) else [], set(g), k) for c, g in zip(d.get(f"{v}_codes", [[]] * len(d)), d["gold_res"])]

    pairs = [(x, y) for x, y in (("A", "B"), ("B", "C"), ("A", "C")) if x in names and y in names]
    tests = []
    for x, y in pairs:
        better, worse, p = mcnemar(hit_array(x, 2), hit_array(y, 2))
        tests.append({"comparison": f"{NAMES[y]} vs {NAMES[x]}", "metric": "resolution hit@2",
                      f"only {y} right": better, f"only {x} right": worse, "p_value": p})
        if f"{x}_fix_match" in df and f"{y}_fix_match" in df:
            ok = df[f"{x}_fix_match"].notna() & df[f"{y}_fix_match"].notna() \
                 & (df[f"{x}_fix_match"] != "no_fix_in_reference")
            a = df.loc[ok, f"{x}_fix_match"].isin(["same", "partial"])
            b = df.loc[ok, f"{y}_fix_match"].isin(["same", "partial"])
            better, worse, p = mcnemar(a, b)
            tests.append({"comparison": f"{NAMES[y]} vs {NAMES[x]}", "metric": "judge same or partial",
                          f"only {y} right": better, f"only {x} right": worse, "p_value": p})

    lines = [f"# VoC recommendation comparison ({split} split)", "",
             f"{len(df)} held-out VoCs, the same rows for every variant. Generated {datetime.now():%Y-%m-%d %H:%M}.",
             "Values are means with 95% bootstrap intervals.", "",
             "## Resolution match (codes)", "",
             "| Variant | hit@1 | hit@2 | hit@3 | cause top-1 | cause top-3 | retrieval recall@15 |",
             "|---|---|---|---|---|---|---|"]
    for v in names + ["B1"]:
        mm = metrics[v]
        lines.append(f"| {NAMES[v]} | {_fmt(mm['hit@1'])} | {_fmt(mm['hit@2'])} | {_fmt(mm['hit@3'])} | "
                     f"{_fmt(mm.get('cause_top1'))} | {_fmt(mm.get('cause_top3'))} | {_fmt(mm.get('retrieval_recall@15'))} |")
    if "A" in names:
        mm = metrics["A_without_leak_suspects"]
        lines.append(f"| Old RAG, leak suspects removed ({mm['rows']} rows) | {_fmt(mm['hit@1'])} | {_fmt(mm['hit@2'])} | n/a | | | |")
    if any(f"{v}_fix_match" in df for v in names):
        lines += ["", "## Reply quality (Qwen judge vs the resolution support sent)", "",
                  "| Variant | same fix | same or partial | same or valid alternative | unsafe | mean score 1-5 |",
                  "|---|---|---|---|---|---|"]
        for v in names:
            j = metrics[v].get("judge")
            if j:
                score = "n/a" if j["mean_score"] is None else f"{j['mean_score']:.2f}"
                lines.append(f"| {NAMES[v]} | {_pct(j['same_fix'])} | {_pct(j['same_or_partial'])} | "
                             f"{_pct(j['same_or_valid_alternative'])} | {_pct(j['unsafe_rate'])} | {score} |")
    if tests:
        lines += ["", "## Paired tests (McNemar, same VoCs)", "",
                  "| Comparison | Metric | Only new right | Only old right | p-value |", "|---|---|---|---|---|"]
        for t in tests:
            counts = [val for key, val in t.items() if key.startswith("only")]
            lines.append(f"| {t['comparison']} | {t['metric']} | {counts[0]} | {counts[1]} | {t['p_value']:.4f} |")
        lines.append("")
        lines.append("p < 0.05: the difference is unlikely to be chance on this sample.")
    lines += ["", "## Speed and failures", "", "| Variant | median s | p95 s | errors |", "|---|---|---|---|"]
    for v in names:
        mm = metrics[v]
        lines.append(f"| {NAMES[v]} | {mm['latency_median_s'] or 0:.1f} | {mm['latency_p95_s'] or 0:.1f} | {mm['errors']} |")
    notes = ["", "## How to read this", "",
             "- Codes: the resolution support sent was labeled with 1-2 resolution codes; hit@k = one of the top k "
             "recommended codes is among them. The old RAG answer is labeled the same way (at most 2 codes), so "
             "compare it on hit@1 and hit@2.",
             "- B and C share the classifier, playbook and reply; they differ only in retrieval. "
             "A vs B shows what the playbook adds; B vs C shows what the new retrieval adds.",
             "- Judge: Qwen compares each reply with the resolution text support sent; trust it after "
             "`judge-agreement` shows >= 0.8 agreement with a human spot check.",
             "- B1 ignores the VoC text: any variant close to it is not using the text well."]
    if "A" in names:
        notes.append(f"- Old RAG answers nearly identical to the reference ({int(df['A_leak_suspect'].sum())} rows) "
                     "probably retrieved the test VoC itself from its index; the leak-free row excludes them.")
    if "B" in variants and hasattr(variants["B"], "retriever") and isinstance(variants["B"].retriever, OldSearchRetriever):
        s = variants["B"].retriever.stats
        notes.append(f"- Old search: {s['hits']} hits returned, {s['matched']} matched to labeled training VoCs "
                     "(test rows and unlabeled hits are dropped). A low share means B ran with few neighbours.")
    (folder / "report.md").write_text("\n".join(lines + notes) + "\n", encoding="utf-8")
    (folder / "metrics.json").write_text(json.dumps({"metrics": metrics, "tests": tests}, indent=2, default=str),
                                         encoding="utf-8")
    flat = df.copy()
    for col in flat.columns:
        if flat[col].map(lambda x: isinstance(x, list)).any():
            flat[col] = flat[col].map(lambda x: ", ".join(x) if isinstance(x, list) else x)
    flat.to_excel(folder / "rows.xlsx", index=False)
    log.info("report: %s", folder / "report.md")
    return {"folder": str(folder), "metrics": metrics, "tests": tests}
