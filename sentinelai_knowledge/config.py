"""Config. The slice is a value, never a hardcoded constant (D5)."""
from __future__ import annotations
import os, json


DEFAULTS = {
    "paths": {"data": "data", "nvd": "data/nvd", "out": "out"},
    "sources": {
        "nvd": {"scope": {"force_include_file": None, "min_cvss": 9.0,
                          "min_year": 2022, "always_include": []}},
        "owasp": {"editions": ["2021", "2025"], "default_edition": "2021"},
    },
    # revision is pinned, not None. A model name alone does not pin weights: BAAI/bge-m3
    # today and BAAI/bge-m3 after an upstream re-release are the same name over different
    # numbers, and every score computed across that boundary is quietly wrong. SEC-48 compares
    # this against the query-time embedder and refuses to start when they differ, which it
    # cannot do if we publish None.
    "embedding": {"model": "BAAI/bge-m3",
                  "revision": "5617a9f61b028005a4858fdac845db406aefb181",
                  "dense_dim": 1024,
                  "use_fp16": False, "batch_size": 8, "shard_every": 2000},
    "qdrant": {"batch": 16},
}


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base.get(k, {}), v) if isinstance(v, dict) and isinstance(
            base.get(k), dict) else v
    return out


def load(path=None) -> dict:
    cfg = DEFAULTS
    if path and os.path.exists(path):
        try:
            import yaml
            cfg = _merge(DEFAULTS, yaml.safe_load(open(path)) or {})
        except ImportError:
            cfg = _merge(DEFAULTS, json.load(open(path)))
    return cfg


def scope_from(cfg) -> "object":
    from .loaders import Scope
    s = cfg["sources"]["nvd"]["scope"]
    force = []
    f = s.get("force_include_file")
    if f and os.path.exists(f):
        force = [l.strip() for l in open(f) if l.strip().startswith("CVE-")]
    return Scope(force_include=force, min_cvss=s.get("min_cvss"),
                 min_year=s.get("min_year"),
                 always_include=s.get("always_include") or [])
