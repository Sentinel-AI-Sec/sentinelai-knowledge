"""Top-level orchestration: SEC-06 -> SEC-07 -> SEC-08 -> SEC-09 -> SEC-10."""
from __future__ import annotations
import os, json, itertools
from . import loaders, preprocess, manifest as mf


def load_all(data_dir, nvd_dir=None, scope=None, editions=("2021", "2025"),
             nvd_limit=None, verbose=True):
    """SEC-06. Returns (entries, per-source counts)."""
    paths = {
        "ATTACK": os.path.join(data_dir, "enterprise-attack.json"),
        "CAPEC": os.path.join(data_dir, "stix-capec.json"),
        "CWE": os.path.join(data_dir, "cwec_latest.xml"),
        "OWASP": os.path.join(data_dir, "Top10"),
    }
    entries, counts = [], {}

    def take(name, it):
        got = list(it)
        for e in got:
            e.validate(from_loader=True)      # fails at the moment of the bug
        counts[name] = len(got)
        entries.extend(got)
        if verbose:
            avg = sum(len(e.text) for e in got) // max(len(got), 1)
            print(f"  {name:<8} {len(got):>6} entries   avg text {avg:>5} chars")

    if os.path.exists(paths["CWE"]):
        take("CWE", loaders.load_cwe(paths["CWE"]))
    if os.path.exists(paths["ATTACK"]):
        take("ATTACK", loaders.load_attack(paths["ATTACK"]))
    if os.path.exists(paths["CAPEC"]):
        take("CAPEC", loaders.load_capec(paths["CAPEC"]))
    if os.path.isdir(paths["OWASP"]):
        take("OWASP", loaders.load_owasp(paths["OWASP"], editions))
    if nvd_dir and os.path.isdir(nvd_dir):
        take("NVD", loaders.load_nvd(nvd_dir, scope, limit=nvd_limit))

    return entries, counts, paths


def probe(data_dir, nvd_dir=None, scope=None, nvd_limit=200):
    """Cheap smoke test: do the loaders see anything at all?"""
    entries, counts, _ = load_all(data_dir, nvd_dir, scope, nvd_limit=nvd_limit)
    print(f"\n  {'TOTAL':<8} {len(entries):>6}")
    zero = [k for k, v in counts.items() if v == 0]
    if zero:
        print(f"\n  !! ZERO entries from: {zero} - wrong path, or a field name "
              f"changed upstream. Inspect the file before touching the parser.")
    dirty = sum(1 for e in entries if "http" in e.text or "CVSS:" in e.text)
    print(f"  entries whose text still has urls/cvss: {dirty}  "
          f"(expected - that is SEC-07's job)")
    return entries, counts
