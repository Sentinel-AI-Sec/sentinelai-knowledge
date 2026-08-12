"""NVD loader.  (SEC-06)

Contains the fix for silent bug #2: NVD stores `metrics` as a LIST because
more than one organisation can score the same CVE.  Taking [0] gives you a
third party's score instead of NIST's roughly half the time on multi-scored
records, and the list order is not guaranteed.  pick_metric() states the
intent: prefer type == "Primary".
"""
from __future__ import annotations
import json, os, glob, re
from typing import Iterator, Iterable, Optional
from ..models import RawEntry, make

SEVERITY_FROM_SCORE = [(9.0, "CRITICAL"), (7.0, "HIGH"), (4.0, "MEDIUM"), (0.1, "LOW")]


def _iter_records(obj) -> Iterator[dict]:
    """The mirror, the API and the per-file dumps all wrap CVEs differently.
    Accept every shape rather than guessing which one you were handed."""
    if isinstance(obj, list):
        for o in obj:
            yield from _iter_records(o)
        return
    if not isinstance(obj, dict):
        return
    for key in ("cve_items", "CVE_Items", "vulnerabilities"):
        if key in obj:
            for it in obj[key]:
                yield it.get("cve", it) if isinstance(it, dict) else it
            return
    if "cve" in obj and isinstance(obj["cve"], dict):
        yield obj["cve"]
    elif "id" in obj and "descriptions" in obj:
        yield obj


def pick_metric(metrics: dict) -> tuple[Optional[str], Optional[dict]]:
    """<<< BUG 2 FIX >>>  Choose the authoritative CVSS entry, not entry [0]."""
    for key in ("cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        entries = metrics.get(key) or []
        if not entries:
            continue
        primary = [e for e in entries if e.get("type") == "Primary"]
        nist = [e for e in entries if "nvd@nist.gov" in str(e.get("source", ""))]
        return key, (primary or nist or entries)[0]
    return None, None


def _severity(score, declared) -> str:
    if declared:
        return str(declared).upper()
    if score is None:
        return "UNKNOWN"          # NVD enrichment backlog. Keep the record.
    for cut, label in SEVERITY_FROM_SCORE:
        if score >= cut:
            return label
    return "LOW"


def _packages(cve: dict, limit: int = 8) -> list[str]:
    """vendor:product from the CPE list. Never store the full CPE strings -
    they are machine notation and would bloat every payload."""
    out = []
    for cfg in cve.get("configurations", []) or []:
        for node in (cfg.get("nodes") or []) if isinstance(cfg, dict) else []:
            for m in node.get("cpeMatch", []) or []:
                parts = (m.get("criteria") or "").split(":")
                if len(parts) > 5:
                    tag = f"{parts[3]}:{parts[4]}"
                    if tag not in out:
                        out.append(tag)
                if len(out) >= limit:
                    return out
    return out


class Scope:
    """The slice (D4/D5). Configuration, never a hardcoded value."""

    def __init__(self, force_include=(), min_cvss=None, min_year=None, always_include=()):
        self.force = {c.upper() for c in force_include} | {c.upper() for c in always_include}
        self.min_cvss = min_cvss
        self.min_year = min_year
        self.stats = {"kept_forced": 0, "kept_breadth": 0, "dropped_scope": 0,
                      "dropped_rejected": 0}

    def keep(self, cve_id, score, year) -> bool:
        if cve_id.upper() in self.force:
            self.stats["kept_forced"] += 1
            return True
        if self.min_cvss is not None and (score is None or score < self.min_cvss):
            self.stats["dropped_scope"] += 1
            return False
        if self.min_year is not None and (year is None or year < self.min_year):
            self.stats["dropped_scope"] += 1
            return False
        self.stats["kept_breadth"] += 1
        return True


def load_nvd(path: str, scope: Scope | None = None,
             limit: int | None = None) -> Iterator[RawEntry]:
    scope = scope or Scope()
    files = sorted(glob.glob(os.path.join(path, "**", "*.json"), recursive=True))
    n = 0
    for fp in files:
        try:
            data = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        for cve in _iter_records(data):
            cid = cve.get("id") or cve.get("CVE_data_meta", {}).get("ID")
            if not cid:
                continue

            # REJECTED records carry a placeholder description. Never ingest them.
            if str(cve.get("vulnStatus", "")).lower().startswith("reject"):
                scope.stats["dropped_rejected"] += 1
                continue

            desc = next((d.get("value") for d in cve.get("descriptions", [])
                         if d.get("lang") == "en"), None)
            if not desc or desc.strip().startswith("** REJECT"):
                scope.stats["dropped_rejected"] += 1
                continue

            key, metric = pick_metric(cve.get("metrics") or {})
            cd = (metric or {}).get("cvssData", {})
            score = cd.get("baseScore")
            year = None
            if cve.get("published"):
                try:
                    year = int(str(cve["published"])[:4])
                except ValueError:
                    pass

            if not scope.keep(cid, score, year):
                continue

            cwes = []
            for w in cve.get("weaknesses", []) or []:
                for d in w.get("description", []) or []:
                    v = d.get("value", "")
                    if v.startswith("CWE-") and v not in cwes:
                        cwes.append(v)

            yield make(
                id=f"nvd-{cid}", text=desc, source="NVD", natural_id=cid,
                content_type="description",
                cve_id=cid,
                cwe_id=cwes[0] if cwes else None,
                cwe_ids=cwes or None,
                cvss=score,
                cvss_version=key,
                cvss_source=(metric or {}).get("source"),
                severity=_severity(score, cd.get("baseSeverity")),
                published_year=year,
                package=_packages(cve) or None,
                title=cid,
            )
            n += 1
            if limit and n >= limit:
                return
