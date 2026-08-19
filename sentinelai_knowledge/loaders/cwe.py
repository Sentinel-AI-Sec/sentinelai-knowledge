"""CWE catalog loader.  (SEC-06 - the addition that fixes a broken path)

Why this source exists at all: every code and infra finding resolves to a
bare CWE via the rule-mapping table (SCS0028 -> CWE-502).  Retrieval then
exact-filters Qdrant for cwe_id = "CWE-284".  Without CWE records in the
corpus that filter returns CVEs merely TAGGED with that CWE - hundreds of
unrelated records about printer firmware - and hands them to Red as
grounding for an IAM misconfiguration.  It does not crash.  It does not
return empty.  It returns something confident and wrong.

Two chunks per weakness: description (routed both) and mitigations
(routed defense).  Related_Attack_Patterns is the official CWE->CAPEC
bridge, which is what lets an infra finding with no CVE reach a technique.
"""
from __future__ import annotations
import re, xml.etree.ElementTree as ET
from collections import Counter
from typing import Iterator
from ..models import RawEntry, make

DEAD_STATUS = {"deprecated", "obsolete"}
_TAG = re.compile(r"<[^>]+>")


def _tag(el) -> str:
    return el.tag.split("}")[-1]


def _text(el) -> str:
    """Descriptions carry XHTML markup (<xhtml:p>). Flatten it."""
    if el is None:
        return ""
    raw = "".join(el.itertext())
    return re.sub(r"\s+", " ", _TAG.sub(" ", raw)).strip()


def _find(parent, name):
    for c in parent:
        if _tag(c) == name:
            return c
    return None


def _findall(parent, name):
    return [c for c in parent if _tag(c) == name]


def load_cwe(path: str) -> Iterator[RawEntry]:
    root = ET.parse(path).getroot()
    for w in root.iter():
        if _tag(w) != "Weakness":
            continue
        wid = w.attrib.get("ID")
        if not wid:
            continue
        if str(w.attrib.get("Status", "")).lower() in DEAD_STATUS:
            continue

        cwe_id = f"CWE-{wid}"
        name = w.attrib.get("Name", "")

        capecs = []
        rap = _find(w, "Related_Attack_Patterns")
        if rap is not None:
            for r in _findall(rap, "Related_Attack_Pattern"):
                cid = r.attrib.get("CAPEC_ID")
                if cid:
                    capecs.append(f"CAPEC-{cid}")

        common = dict(source="CWE", natural_id=cwe_id, cwe_id=cwe_id, title=name,
                      abstraction=w.attrib.get("Abstraction"),
                      status=w.attrib.get("Status"),
                      capec_ids=capecs or None,
                      capec_id=capecs[0] if capecs else None)

        # ---- chunk A: what the weakness IS -------------------------------
        desc = _text(_find(w, "Description"))
        ext = _text(_find(w, "Extended_Description"))
        body = f"{name}. {desc} {ext}".strip()
        if desc:
            yield make(id=f"cwe-{wid}", text=body, content_type="description", **common)

        # ---- chunk B: how to FIX it (this is what Blue cites) -------------
        pm = _find(w, "Potential_Mitigations")
        if pm is not None:
            parts = []
            for m in _findall(pm, "Mitigation"):
                phase = _text(_find(m, "Phase"))
                mtext = _text(_find(m, "Description"))
                if mtext:
                    parts.append(f"{phase}: {mtext}" if phase else mtext)
            if parts:
                yield make(id=f"cwe-{wid}-mitigations",
                           text=f"Mitigations for {name}. " + " ".join(parts),
                           content_type="mitigation", **common)


def describe(path: str) -> dict:
    root = ET.parse(path).getroot()
    ws = [w for w in root.iter() if _tag(w) == "Weakness"]
    return {
        "weaknesses_total": len(ws),
        "status": dict(Counter(w.attrib.get("Status") for w in ws)),
        "abstraction": dict(Counter(w.attrib.get("Abstraction") for w in ws)),
        "with_related_attack_patterns":
            sum(1 for w in ws if _find(w, "Related_Attack_Patterns") is not None),
        "with_mitigations":
            sum(1 for w in ws if _find(w, "Potential_Mitigations") is not None),
    }
