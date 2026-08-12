"""SEC-07 - preprocess, chunk, enrich, route.

ORDER MATTERS AND THE BRIEF HAS IT WRONG.
The brief says clean -> dedupe -> enrich -> chunk.  That breaks OWASP:
cleaning strips '#', chunking splits on '##'.  Correct order, used here:

    chunk -> clean -> dedupe -> enrich -> route

Routing lives HERE and nowhere else.  It is policy, and policy in two
places is a decision made twice.
"""
from __future__ import annotations
import re
from collections import defaultdict, Counter
from typing import Iterable, Iterator
from .models import RawEntry, make

# ---------------------------------------------------------------- cleaning
CVSS_VECTOR = re.compile(r"CVSS:[0-9.]+/[A-Z:/]+")
URL = re.compile(r"https?://\S+|\(https?://[^)]+\)")
MD_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
CITATION = re.compile(r"\(Citation:[^)]*\)")
XHTML = re.compile(r"<[^>]{1,80}>")
CODE_FENCE = re.compile(r"```.*?```", re.S)
MD_SYM = re.compile(r"[*_`>|]|^#{1,6}\s*", re.M)
WS = re.compile(r"\s+")

MIN_USEFUL_CHARS = 40


def clean(text: str) -> str:
    t = CODE_FENCE.sub(" ", text or "")
    t = CITATION.sub(" ", t)
    t = MD_LINK.sub(r"\1", t)          # keep the link TEXT, drop the target
    t = URL.sub(" ", t)
    t = CVSS_VECTOR.sub(" ", t)
    t = XHTML.sub(" ", t)
    t = MD_SYM.sub(" ", t)
    t = t.replace("\\", " ")
    return WS.sub(" ", t).strip()


def is_over_cleaned(before: str, after: str) -> bool:
    """A guard against the opposite failure. Deleting too much leaves stubs
    like 'A flaw allows attackers to.' - readable, useless, and silent."""
    if len(after) < MIN_USEFUL_CHARS:
        return True
    return len(before) > 200 and len(after) < 0.25 * len(before)


# ---------------------------------------------------------------- chunking
HEADING = re.compile(r"^(#{2,3})\s+(.+)$", re.M)


def _approx_tokens(s: str) -> int:
    return len(s) // 4                 # 1 token ~ 4 characters. Good enough.


def chunk_owasp(entry: RawEntry, max_tokens=800, min_tokens=30) -> Iterator[RawEntry]:
    """The only source that needs prose chunking. Split on ## / ### headings."""
    text = entry.text
    marks = [(m.start(), m.group(2).strip()) for m in HEADING.finditer(text)]
    if not marks:
        yield entry
        return
    bounds = [m[0] for m in marks] + [len(text)]
    for i, (start, heading) in enumerate(marks):
        body = text[start:bounds[i + 1]]
        if _approx_tokens(body) < min_tokens:
            continue
        pieces = [body]
        if _approx_tokens(body) > max_tokens:
            pieces, cur = [], ""
            for para in body.split("\n\n"):
                if _approx_tokens(cur + para) > max_tokens and cur:
                    pieces.append(cur); cur = f"{heading}. {para}"
                else:
                    cur += "\n\n" + para
            if cur.strip():
                pieces.append(cur)
        for j, p in enumerate(pieces):
            pl = dict(entry.payload)
            pl["section"] = heading
            suffix = f"-s{i:02d}" + (f"-{j}" if len(pieces) > 1 else "")
            yield RawEntry(id=f"{entry.id}{suffix}", text=p, payload=pl)


def chunk(entries: Iterable[RawEntry]) -> Iterator[RawEntry]:
    """CVE / CWE / ATT&CK / CAPEC records are already short and self-contained.
    Cutting them up destroys their meaning. Only OWASP gets split."""
    for e in entries:
        if e.payload.get("source") == "OWASP":
            yield from chunk_owasp(e)
        else:
            yield e


# ---------------------------------------------------------------- dedupe
def dedupe(entries: Iterable[RawEntry], stats=None) -> Iterator[RawEntry]:
    """Key on entry id, NOT natural_id - CWE emits two entries per weakness
    (description + mitigations) that legitimately share a natural_id."""
    seen = set()
    for e in entries:
        if e.id in seen:
            if stats is not None:
                stats["dropped_duplicate"] += 1
            continue
        seen.add(e.id)
        yield e


# ---------------------------------------------------------------- enrich
def build_link_index(entries: list[RawEntry]) -> dict:
    """CAPEC ships its own CWE and ATT&CK cross-references, and the CWE
    catalog ships Related_Attack_Patterns.  So the CVE->CWE->CAPEC->technique
    path is available officially; CVE2CAPEC is a redundancy check, not a
    dependency.  One less third party for citation-bearing data."""
    cwe2capec, capec2tech = defaultdict(list), {}
    for e in entries:
        p = e.payload
        if p["source"] == "CWE":
            for c in p.get("capec_ids") or []:
                if c not in cwe2capec[p["cwe_id"]]:
                    cwe2capec[p["cwe_id"]].append(c)
        elif p["source"] == "CAPEC" and p.get("capec_id"):
            for c in p.get("cwe_ids") or []:
                if p["capec_id"] not in cwe2capec[c]:
                    cwe2capec[c].append(p["capec_id"])
            if p.get("technique_ids"):
                capec2tech.setdefault(p["capec_id"], p["technique_ids"])
    return {"cwe2capec": dict(cwe2capec), "capec2tech": capec2tech}


def enrich(entries: Iterable[RawEntry], links: dict,
           cve2capec: dict | None = None, stats=None) -> Iterator[RawEntry]:
    cwe2capec, capec2tech = links["cwe2capec"], links["capec2tech"]
    for e in entries:
        p = e.payload
        cwe = p.get("cwe_id")
        if cwe and not p.get("capec_ids") and cwe in cwe2capec:
            p["capec_ids"] = cwe2capec[cwe][:8]
            p.setdefault("capec_id", p["capec_ids"][0])
            if stats is not None:
                stats["enriched_capec"] += 1
        if p.get("capec_id") and not p.get("technique_id"):
            techs = capec2tech.get(p["capec_id"])
            if techs:
                p["technique_id"] = techs[0]
                p["technique_ids"] = techs
                if stats is not None:
                    stats["enriched_technique"] += 1
        if cve2capec and p.get("cve_id") in (cve2capec or {}):
            extra = cve2capec[p["cve_id"]]
            p.setdefault("cwe_id", (extra.get("CWE") or [None])[0])
        yield e


# ---------------------------------------------------------------- routing
# D2 - route per FIELD, not per source. Routing whole files to offense or
# defense throws away every piece of defensive content inside ATT&CK and
# CAPEC, which is what left the defense collection at ~60 chunks.
ROUTING_TABLE = {
    ("NVD",    "description"):  "both",
    ("CWE",    "description"):  "both",
    ("CWE",    "mitigation"):   "defense",
    ("ATTACK", "description"):  "offense",
    ("ATTACK", "detection"):    "defense",
    ("ATTACK", "mitigation"):   "defense",
    ("CAPEC",  "description"):  "offense",
    ("CAPEC",  "mitigation"):   "defense",
    ("CAPEC",  "prerequisite"): "both",
    ("OWASP",  "guidance"):     "defense",
}


def route(entries: Iterable[RawEntry], stats=None) -> Iterator[RawEntry]:
    for e in entries:
        key = (e.payload["source"], e.payload["content_type"])
        r = ROUTING_TABLE.get(key)
        if r is None:
            raise KeyError(f"{e.id}: no routing rule for {key}. Add one to "
                           f"ROUTING_TABLE - a chunk with no routing goes "
                           f"nowhere and can never be found.")
        e.payload["routing"] = r
        if stats is not None:
            stats[f"routed_{r}"] += 1
        yield e


# ---------------------------------------------------------------- pipeline
def run(raw: Iterable[RawEntry], corpus_version: str,
        cve2capec: dict | None = None) -> tuple[list[RawEntry], dict]:
    stats = Counter()
    entries = list(raw)
    stats["raw_in"] = len(entries)

    entries = list(chunk(entries))                       # 1. chunk (headings intact)
    stats["after_chunk"] = len(entries)

    kept = []                                            # 2. clean
    for e in entries:
        before = e.text
        e.text = clean(before)
        if is_over_cleaned(before, e.text):
            stats["dropped_over_cleaned"] += 1
            continue
        kept.append(e)
    entries = kept

    entries = list(dedupe(entries, stats))               # 3. dedupe
    links = build_link_index(entries)
    entries = list(enrich(entries, links, cve2capec, stats))   # 4. enrich
    entries = list(route(entries, stats))                # 5. route

    for e in entries:
        e.payload["corpus_version"] = corpus_version
        e.validate(from_loader=False)

    stats["final"] = len(entries)
    stats["link_index_cwe2capec"] = len(links["cwe2capec"])
    return entries, dict(stats)
