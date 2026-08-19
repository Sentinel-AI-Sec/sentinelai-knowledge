"""MITRE ATT&CK Enterprise loader.  (SEC-06)

Contains the fix for silent bug #3: the tactic list is read out of the
bundle's own x-mitre-matrix object instead of being hardcoded.  Every blog
post lists 14 tactics; the bundle may have more.  Hardcode the old list and
every technique in a tactic that isn't on it gets no order number, so
chain traversal silently skips those hops.

Also handles the fact that x_mitre_detection may not exist any more.
Detection content moved to x-mitre-analytic objects in recent releases.
We try both and REPORT which one we found, rather than assuming.
"""
from __future__ import annotations
import json
from collections import defaultdict
from typing import Iterator
from ..models import RawEntry, make

ATTACK_SRC = "mitre-attack"


def _ext_id(obj, source_name=ATTACK_SRC):
    for r in obj.get("external_references", []) or []:
        if r.get("source_name") == source_name and r.get("external_id"):
            return r["external_id"]
    return None


def tactic_order(objects: list[dict]) -> list[str]:
    """<<< BUG 3 FIX >>>  Read the order from the file. Never hardcode it."""
    tactics = {o["id"]: o for o in objects if o.get("type") == "x-mitre-tactic"}
    matrices = [o for o in objects if o.get("type") == "x-mitre-matrix"]
    if matrices and tactics:
        refs = matrices[0].get("tactic_refs", [])
        order = [tactics[r].get("x_mitre_shortname") for r in refs if r in tactics]
        if order:
            return [t for t in order if t]
    # fall back to whatever tactics exist, alphabetically, and say so loudly
    return sorted({t.get("x_mitre_shortname") for t in tactics.values() if t.get("x_mitre_shortname")})


def _live(o) -> bool:
    # revoked and x_mitre_deprecated are TWO DIFFERENT FIELDS. Check both.
    return not o.get("revoked") and not o.get("x_mitre_deprecated")


def load_attack(path: str) -> Iterator[RawEntry]:
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    order = tactic_order(objs)
    rank = {t: i + 1 for i, t in enumerate(order)}

    by_id = {o["id"]: o for o in objs if o.get("id")}

    # course-of-action -> techniques it mitigates, via relationship objects
    mitigates = defaultdict(list)
    detects = defaultdict(list)
    for r in objs:
        if r.get("type") != "relationship":
            continue
        src, tgt = r.get("source_ref"), r.get("target_ref")
        if not src or not tgt:
            continue
        if r.get("relationship_type") == "mitigates":
            mitigates[src].append(tgt)
        elif r.get("relationship_type") == "detects":
            detects[src].append(tgt)

    # ---------------------------------------------------------- techniques
    for o in objs:
        if o.get("type") != "attack-pattern" or not _live(o):
            continue
        tid = _ext_id(o)
        if not tid or not o.get("description"):
            continue
        tactics = [p.get("phase_name") for p in o.get("kill_chain_phases", [])
                   if p.get("kill_chain_name") == ATTACK_SRC]
        yield make(
            id=f"attack-{tid}", text=o["description"], source="ATTACK",
            natural_id=tid, content_type="description",
            technique_id=tid, title=o.get("name"),
            tactic=tactics[0] if tactics else None, tactics=tactics or None,
            tactic_rank=rank.get(tactics[0]) if tactics else None,
            platforms=o.get("x_mitre_platforms") or None,
            is_subtechnique=bool(o.get("x_mitre_is_subtechnique")),
        )

        # legacy detection field - present in older bundles only
        if o.get("x_mitre_detection"):
            yield make(
                id=f"attack-{tid}-detection", text=o["x_mitre_detection"],
                source="ATTACK", natural_id=tid, content_type="detection",
                technique_id=tid, title=f"Detecting {o.get('name')}",
                tactic=tactics[0] if tactics else None,
            )

    # ---------------------------------------------------------- mitigations
    for o in objs:
        if o.get("type") != "course-of-action" or not _live(o):
            continue
        mid = _ext_id(o)
        if not mid or not o.get("description"):
            continue
        techs = [_ext_id(by_id[t]) for t in mitigates.get(o["id"], []) if t in by_id]
        yield make(
            id=f"attack-{mid}", text=o["description"], source="ATTACK",
            natural_id=mid, content_type="mitigation",
            mitigation_id=mid, title=o.get("name"),
            technique_ids=[t for t in techs if t] or None,
        )

    # ------------------------------------------- analytics (modern detection)
    for o in objs:
        if o.get("type") != "x-mitre-analytic" or not _live(o):
            continue
        aid = _ext_id(o) or str(o.get("id", "unknown")).split("--")[-1][:8]
        body = o.get("description") or o.get("x_mitre_description") or ""
        if not body.strip():
            continue
        techs = [_ext_id(by_id[t]) for t in detects.get(o["id"], []) if t in by_id]
        yield make(
            id=f"attack-analytic-{aid}".lower(), text=body, source="ATTACK",
            natural_id=str(aid), content_type="detection",
            analytic_id=str(aid), title=o.get("name"),
            technique_ids=[t for t in techs if t] or None,
        )


def describe(path: str) -> dict:
    """What the file actually contains. Print this before trusting anything."""
    objs = json.load(open(path, encoding="utf-8"))["objects"]
    from collections import Counter
    tech = [o for o in objs if o.get("type") == "attack-pattern"]
    return {
        "types": dict(Counter(o.get("type") for o in objs).most_common(12)),
        "techniques_total": len(tech),
        "techniques_live": sum(1 for o in tech if _live(o)),
        "with_x_mitre_detection": sum(1 for o in tech if o.get("x_mitre_detection")),
        "analytics": sum(1 for o in objs if o.get("type") == "x-mitre-analytic"),
        "courses_of_action_live": sum(1 for o in objs
                                      if o.get("type") == "course-of-action" and _live(o)),
        "tactic_order": tactic_order(objs),
    }
