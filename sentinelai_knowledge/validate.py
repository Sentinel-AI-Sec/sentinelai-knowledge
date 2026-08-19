"""SEC-10 - corpus validation harness.

The acceptance criterion that carries the weight is the last one:
a failure must distinguish an INGEST GAP (the source is not in the corpus)
from a RANKING ISSUE (it is there but outnumbered).  Those have completely
different fixes, and without the distinction you will spend a day tuning
retrieval for a problem that is actually a missing loader.

Also implements D11: every CWE the rule-mapping table can emit must resolve
to at least one chunk whose source is CWE - not merely a CVE tagged with it.
That is the one test that catches the dangerous failure, where retrieval
returns something confident and irrelevant so grounding coverage reports
100% while the grounding is meaningless.
"""
from __future__ import annotations
from .store import COLLECTIONS, counts_by_source

MIN_DEFENSE_CHUNKS = 3000
MIN_DEFENSE_SOURCES = 3


class Result:
    def __init__(self):
        self.checks = []

    def add(self, name, passed, detail="", kind=""):
        self.checks.append({"check": name, "pass": bool(passed),
                            "detail": detail, "kind": kind})
        flag = "PASS" if passed else "FAIL"
        k = f" [{kind}]" if kind else ""
        print(f"  [{flag}]{k} {name}" + (f" - {detail}" if detail else ""))
        return passed

    @property
    def ok(self):
        return all(c["pass"] for c in self.checks)

    def summary(self):
        p = sum(1 for c in self.checks if c["pass"])
        return {"passed": p, "failed": len(self.checks) - p, "checks": self.checks}


# ------------------------------------------------------------------ search
def _dense_query(emb, text):
    return emb.embed_both([text])[0][0]


def search_dense(client, collection, emb, text, top_k=10, flt=None):
    res = client.query_points(collection_name=collection,
        query=_dense_query(emb, text), using="dense",
        limit=top_k, query_filter=flt, with_payload=True)
    return [(p.payload.get("chunk_id"), p.score, p.payload) for p in res.points]


def search_hybrid(client, collection, emb, text, top_k=10, flt=None):
    """Dense + sparse fused with RRF. Sparse catches rare exact identifiers
    like CVE-2021-44228 that dense embeddings blur."""
    from qdrant_client.models import Prefetch, SparseVector, FusionQuery, Fusion
    dl, sl = emb.embed_both([text])
    dense, s = dl[0], sl[0]
    if not s["indices"]:
        return search_dense(client, collection, emb, text, top_k, flt)
    res = client.query_points(
        collection_name=collection,
        prefetch=[Prefetch(query=dense, using="dense", limit=top_k*4, filter=flt),
                  Prefetch(query=SparseVector(indices=s["indices"],
                                              values=s["values"]),
                           using="sparse", limit=top_k*4, filter=flt)],
        query=FusionQuery(fusion=Fusion.RRF), limit=top_k, with_payload=True)
    return [(p.payload.get("chunk_id"), p.score, p.payload) for p in res.points]


# ------------------------------------------------------------------ checks
def check_composition(client, res: Result):
    """Every source present and reachable via a source-filtered query."""
    comp = {}
    for c in COLLECTIONS:
        comp[c] = counts_by_source(client, c)
        res.add(f"{c}: has points", comp[c]["_total"] > 0, f"{comp[c]['_total']} points")
    expected = {"offense": ["NVD", "CWE", "ATTACK", "CAPEC"],
                "defense": ["CWE", "ATTACK", "CAPEC", "OWASP"]}
    for c, srcs in expected.items():
        for s in srcs:
            res.add(f"{c}: {s} reachable", comp[c].get(s, 0) > 0,
                    f"{comp[c].get(s, 0)} chunks",
                    kind="ingest gap" if comp[c].get(s, 0) == 0 else "")
    return comp


def check_routing(client, res: Result, comp):
    """F7 - the defense collection must not be a token gesture."""
    d = comp["defense"]
    res.add("defense: OWASP present", d.get("OWASP", 0) > 0, f"{d.get('OWASP',0)}")
    res.add("offense: ATT&CK present", comp["offense"].get("ATTACK", 0) > 0)
    res.add("offense: CAPEC present", comp["offense"].get("CAPEC", 0) > 0)
    live = [s for s in ("NVD", "CWE", "ATTACK", "CAPEC", "OWASP") if d.get(s, 0) > 0]
    res.add(f"defense: >= {MIN_DEFENSE_SOURCES} distinct sources",
            len(live) >= MIN_DEFENSE_SOURCES, ", ".join(live))
    res.add(f"defense: >= {MIN_DEFENSE_CHUNKS} chunks",
            d["_total"] >= MIN_DEFENSE_CHUNKS, f"{d['_total']}")
    # a CVE is useful to both sides, so it must appear in BOTH collections
    res.add("CVE routed to both collections",
            comp["offense"].get("NVD", 0) > 0 and comp["defense"].get("NVD", 0) > 0,
            f"offense={comp['offense'].get('NVD',0)} defense={comp['defense'].get('NVD',0)}")


def check_exact_filters(client, res: Result, cve_ids=(), cwe_ids=()):
    from .store import verify_exact_filter
    for cve in cve_ids:
        hits = verify_exact_filter(client, "offense", "cve_id", cve)
        res.add(f"exact filter cve_id={cve}", bool(hits),
                f"{len(hits)} hits", kind="" if hits else "ingest gap")
    for cwe in cwe_ids:
        hits = verify_exact_filter(client, "offense", "cwe_id", cwe)
        res.add(f"exact filter cwe_id={cwe}", bool(hits), f"{len(hits)} hits")


def check_cwe_resolution(client, res: Result, rule_map_cwes):
    """D11 - the single test that would have caught the missing CWE catalog.

    Filtering cwe_id=CWE-284 returns CVEs merely TAGGED with it unless real
    CWE records exist.  So we require source == 'CWE' specifically."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    missing = []
    for cwe in rule_map_cwes:
        n = client.count(collection_name="offense", exact=True, count_filter=Filter(
            must=[FieldCondition(key="cwe_id", match=MatchValue(value=cwe)),
                  FieldCondition(key="source", match=MatchValue(value="CWE"))])).count
        if n == 0:
            missing.append(cwe)
    cov = 1.0 if not rule_map_cwes else 1 - len(missing) / len(rule_map_cwes)
    res.add("D11 every rule-map CWE resolves to a CWE chunk", not missing,
            f"coverage {cov:.0%}" + (f", missing {missing[:8]}" if missing else ""),
            kind="ingest gap" if missing else "")
    return cov


def diagnose(client, collection, model, query, expected_source, top_k=10):
    """<<< the acceptance criterion that matters >>>
    Expected source absent from top-k. Is it missing, or just outranked?"""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    hits = search_hybrid(client, collection, model, query, top_k)
    sources = [p.get("source") for _, _, p in hits]
    if expected_source in sources:
        return {"verdict": "ok", "top_sources": sources}

    present = client.count(collection_name=collection, exact=True, count_filter=Filter(
        must=[FieldCondition(key="source",
                             match=MatchValue(value=expected_source))])).count
    if present == 0:
        return {"verdict": "INGEST GAP", "top_sources": sources, "in_corpus": 0,
                "fix": f"{expected_source} is not in {collection} at all - "
                       f"check its loader and routing, not retrieval."}
    return {"verdict": "RANKING ISSUE", "top_sources": sources, "in_corpus": present,
            "fix": f"{expected_source} has {present} chunks in {collection} but "
                   f"none ranked. Add a source filter to the semantic path (D13) "
                   f"or over-fetch and filter."}


def check_hybrid_vs_dense(client, res: Result, model, cases, top_k=10):
    """cases: [(query, expected_chunk_id_or_substring, collection)]"""
    d_hits = h_hits = 0
    for q, expect, coll in cases:
        d = [i for i, _, _ in search_dense(client, coll, model, q, top_k)]
        h = [i for i, _, _ in search_hybrid(client, coll, model, q, top_k)]
        d_hits += any(expect in (i or "") for i in d)
        h_hits += any(expect in (i or "") for i in h)
    n = max(len(cases), 1)
    res.add(f"hybrid recall@{top_k} >= dense-only", h_hits >= d_hits,
            f"hybrid {h_hits}/{n} vs dense {d_hits}/{n}",
            kind="ranking issue" if h_hits < d_hits else "")
    return {"dense_recall": d_hits / n, "hybrid_recall": h_hits / n, "cases": n}


def run(client, model=None, rule_map_cwes=(), cve_ids=(), cwe_ids=(),
        recall_cases=(), diagnose_cases=()):
    res = Result()
    print("\n== composition ==")
    comp = check_composition(client, res)
    print("\n== routing ==")
    check_routing(client, res, comp)
    print("\n== exact filters (no vector search) ==")
    check_exact_filters(client, res, cve_ids, cwe_ids)
    print("\n== D11 cwe resolution coverage ==")
    cov = check_cwe_resolution(client, res, rule_map_cwes)

    recall = {}
    if model and recall_cases:
        print("\n== hybrid vs dense ==")
        recall = check_hybrid_vs_dense(client, res, model, recall_cases)

    diags = []
    if model and diagnose_cases:
        print("\n== diagnosis (ingest gap vs ranking issue) ==")
        for q, src, coll in diagnose_cases:
            d = diagnose(client, coll, model, q, src)
            diags.append({"query": q, "expected": src, **d})
            print(f"  {d['verdict']:<14} '{q[:44]}' expecting {src}")
            if d["verdict"] != "ok":
                print(f"      -> {d['fix']}")

    print(f"\n{'ALL CHECKS PASSED' if res.ok else 'FAILURES PRESENT'}: "
          f"{res.summary()['passed']} passed, {res.summary()['failed']} failed")
    return {"composition": comp, "cwe_resolution_coverage": cov,
            "recall": recall, "diagnoses": diags, **res.summary()}
