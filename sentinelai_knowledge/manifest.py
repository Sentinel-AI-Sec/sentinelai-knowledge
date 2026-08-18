"""D6 - the corpus manifest.  Populates scan_jobs.corpus_version (SEC-41).

On demo day: "Snyk found CVE-2025-8834 and you didn't. Why?"  Without this
you debug live.  With it you say "our corpus was NVD snapshot 2026-08-04
filtered to the NuGet ecosystem plus CVSS >= 9.0 from 2022; that is a Maven
advisory scoring 6.1, outside our documented scope."  Same fact - one reads
as a bug, the other as a scope decision.
"""
from __future__ import annotations
import os, json, hashlib
from datetime import datetime, timezone
from collections import Counter


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def new_version() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M")


def build(corpus_version, entries, source_files: dict, embedding: dict,
          scope: dict, stats: dict, collections: dict | None = None,
          validation: dict | None = None, parity: dict | None = None) -> dict:
    per_source = Counter(e.payload["source"] for e in entries)
    per_routing = Counter(e.payload["routing"] for e in entries)
    per_content = Counter(f"{e.payload['source']}/{e.payload['content_type']}"
                          for e in entries)
    sources = []
    for name, path in source_files.items():
        rec = {"name": name, "chunks_out": per_source.get(name, 0)}
        if path and os.path.isfile(path):
            rec["file"] = os.path.basename(path)
            rec["bytes"] = os.path.getsize(path)
            rec["sha256"] = sha256(path)
        elif path and os.path.isdir(path):
            files = [os.path.join(r, f) for r, _, fs in os.walk(path) for f in fs
                     if f.endswith(".json")]
            rec["json_files"] = len(files)
        sources.append(rec)

    return {
        "corpus_version": corpus_version,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding": embedding,
        "scope": scope,
        "sources": sources,
        "chunks": {"total": len(entries), "by_source": dict(per_source),
                   "by_routing": dict(per_routing), "by_content_type": dict(per_content)},
        "pipeline_stats": stats,
        "collections": collections or {},
        "validation": validation or {},

        # SEC-48. embedder.parity_check() records what this model produced for a fixed probe
        # list; the C# side reproduces them at query time and refuses to start on drift. Model
        # and revision are strings a human can mistype into either end and have agree -- these
        # are numbers the model itself produced, which is why they are the real check.
        "parity": parity or {},
    }


def write(manifest: dict, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[manifest] wrote {path}  (corpus_version={manifest['corpus_version']})")
    return path
