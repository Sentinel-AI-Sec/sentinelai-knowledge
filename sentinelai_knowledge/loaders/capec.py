"""CAPEC loader.  (SEC-06)

Contains the fix for silent bug #1.  The brief says CAPEC is "nearly
identical to ATT&CK".  It is not: ATT&CK marks retired entries with
revoked / x_mitre_deprecated; CAPEC HAS NEITHER FIELD - it uses
x_capec_status.  Copy the ATT&CK loader and every retired pattern walks
into your corpus.  Their text is thin, and thin text sits near the centre
of the vector space and scores high against almost any query.  It looks
like a ranking problem; it is an ingest bug.

Keep 'Draft'.  In CAPEC that means published-and-usable, still being
refined - it is the majority of the catalog.
"""
from __future__ import annotations
import json
from collections import defaultdict, Counter
from typing import Iterator
from ..models import RawEntry, make

DEAD_STATUS = {"deprecated", "obsolete"}


def _ext(obj, source_name):
    for r in obj.get("external_references", []) or []:
        if r.get("source_name", "").lower() == source_name.lower() and r.get("external_id"):
            return r["external_id"]
    return None


def _all_ext(obj, source_name):
    return [r["external_id"] for r in obj.get("external_references", []) or []
            if r.get("source_name", "").lower() == source_name.lower() and r.get("external_id")]


def is_live(o) -> bool:
    """<<< BUG 1 FIX >>>  CAPEC's own field, not ATT&CK's."""
    if str(o.get("x_capec_status", "")).lower() in DEAD_STATUS:
        return False
    if str(o.get("name", "")).upper().startswith("DEPRECATED"):
        return False
    return True


def _cwe_ids(o):
    out = []
    for cid in _all_ext(o, "cwe"):
        v = cid if str(cid).upper().startswith("CWE-") else f"CWE-{cid}"
        if v not in out:
            out.append(v)
    return out


def _technique_ids(o):
    out = []
    for r in o.get("external_references", []) or []:
        sn = str(r.get("source_name", "")).lower()
        eid = str(r.get("external_id", ""))
        if sn in ("attack", "mitre-attack", "att&ck") and eid.upper().startswith("T"):
            if eid not in out:
                out.append(eid)
    return out


def load_capec(path: str) -> Iterator[RawEntry]:
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    by_id = {o["id"]: o for o in objs if o.get("id")}

    mitigates = defaultdict(list)
    for r in objs:
        if r.get("type") == "relationship" and r.get("relationship_type") == "mitigates":
            if r.get("source_ref") and r.get("target_ref"):
                mitigates[r["source_ref"]].append(r["target_ref"])

    live_patterns = {}
    for o in objs:
        if o.get("type") != "attack-pattern" or not is_live(o):
            continue
        cid = _ext(o, "capec")
        if not cid or not o.get("id"):
            continue
        cid = cid if str(cid).upper().startswith("CAPEC-") else f"CAPEC-{cid}"
        live_patterns[o["id"]] = cid

        common = dict(
            source="CAPEC", natural_id=cid, capec_id=cid, title=o.get("name"),
            cwe_id=(_cwe_ids(o) or [None])[0], cwe_ids=_cwe_ids(o) or None,
            technique_id=(_technique_ids(o) or [None])[0],
            technique_ids=_technique_ids(o) or None,
            abstraction=o.get("x_capec_abstraction"),
            severity=str(o.get("x_capec_typical_severity") or "").upper() or None,
            status=o.get("x_capec_status"),
        )

        if o.get("description"):
            yield make(id=f"capec-{cid}", text=o["description"],
                       content_type="description", **common)

        # prerequisites double as Blue's validation checklist -> routed 'both'
        pre = o.get("x_capec_prerequisites") or []
        if pre:
            yield make(id=f"capec-{cid}-prereq",
                       text=" ".join(p.strip() for p in pre),
                       content_type="prerequisite", prerequisites=pre, **common)

        # legacy inline mitigations field, present in some releases
        mit = o.get("x_capec_mitigations") or []
        if mit:
            yield make(id=f"capec-{cid}-mitigations",
                       text=" ".join(m.strip() for m in mit),
                       content_type="mitigation", **common)

    # modern shape: mitigations are separate course-of-action objects
    for o in objs:
        if o.get("type") != "course-of-action" or not is_live(o):
            continue
        if not o.get("description"):
            continue
        targets = [live_patterns[t] for t in mitigates.get(o["id"], []) if t in live_patterns]
        if not targets:
            continue                      # orphan mitigation - nothing to cite it against
        anchor = targets[0]
        oid = str(o.get("id", "x")).split("--")[-1][:8]
        yield make(id=f"capec-{anchor}-mitigation-{oid}".lower(),
                   text=o["description"], source="CAPEC", natural_id=anchor,
                   content_type="mitigation", capec_id=anchor,
                   capec_ids=targets, title=o.get("name"))


def describe(path: str) -> dict:
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    ap = [o for o in objs if o.get("type") == "attack-pattern"]
    return {
        "types": dict(Counter(o.get("type") for o in objs).most_common(10)),
        "patterns_total": len(ap),
        "status_counts": dict(Counter(o.get("x_capec_status") for o in ap)),
        "attack_style_check_catches": sum(1 for o in ap if o.get("revoked")
                                          or o.get("x_mitre_deprecated")),
        "capec_style_check_catches": sum(1 for o in ap if not is_live(o)),
        "with_inline_mitigations": sum(1 for o in ap if o.get("x_capec_mitigations")),
        "courses_of_action": sum(1 for o in objs if o.get("type") == "course-of-action"),
    }
