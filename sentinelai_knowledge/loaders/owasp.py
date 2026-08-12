"""OWASP Top 10 loader.  (SEC-06)

NOTE THE ORDERING TRAP.  This loader deliberately KEEPS the markdown
headings in `text`.  The brief's SEC-07 order is clean -> chunk, but
cleaning strips '#' and the chunker splits on '##'.  Clean first and the
chunker has nothing to cut on, so all ten essays go in as ten giant blobs -
and a vector averaging 1,200 words means nothing in particular and matches
nothing well.  Correct order is chunk -> clean, enforced in preprocess.py
and pinned by a test.

Both editions are loaded (2021 and 2025) and tagged with owasp_edition.
120 chunks out of ~37,000 buys you a config flip instead of a re-embed.
"""
from __future__ import annotations
import os, re, glob
from typing import Iterator
from ..models import RawEntry, make

CAT = re.compile(r"^A(\d{1,2})[:_-]?(\d{4})?", re.I)
CWE_REF = re.compile(r"CWE-(\d+)")


def _edition_dirs(root: str, editions) -> list[tuple[str, str]]:
    out = []
    for ed in editions:
        for cand in (os.path.join(root, ed, "docs", "en"), os.path.join(root, ed, "docs")):
            if os.path.isdir(cand):
                out.append((ed, cand))
                break
    return out


def load_owasp(root: str, editions=("2021", "2025")) -> Iterator[RawEntry]:
    for edition, d in _edition_dirs(root, editions):
        for fp in sorted(glob.glob(os.path.join(d, "A*.md"))):
            base = os.path.basename(fp)
            m = CAT.match(base)
            if not m:
                continue                       # front matter / about pages
            body = open(fp, encoding="utf-8", errors="ignore").read()
            if len(body.strip()) < 200:
                continue

            num = m.group(1).zfill(2)
            owasp_id = f"A{num}:{m.group(2) or edition}"
            title = body.strip().split("\n")[0].lstrip("# ").strip() or owasp_id

            # <<< must be parsed into an array, or the exact path can never
            #     reach OWASP content and defense becomes unreachable >>>
            cwe_ids = []
            mapped = re.split(r"##\s*List of Mapped CWEs", body, flags=re.I)
            scan = mapped[1] if len(mapped) > 1 else body
            for c in CWE_REF.findall(scan):
                v = f"CWE-{c}"
                if v not in cwe_ids:
                    cwe_ids.append(v)

            yield make(
                id=f"owasp-{edition}-a{num}", text=body,   # headings intact on purpose
                source="OWASP", natural_id=f"{owasp_id}#{edition}",
                content_type="guidance",
                owasp_id=owasp_id, owasp_edition=edition, title=title,
                cwe_ids=cwe_ids or None, cwe_id=cwe_ids[0] if cwe_ids else None,
            )


def describe(root: str, editions=("2021", "2025")) -> dict:
    out = {}
    for ed, d in _edition_dirs(root, editions):
        files = [os.path.basename(f) for f in glob.glob(os.path.join(d, "A*.md"))]
        out[ed] = {"dir": d, "category_files": len([f for f in files if CAT.match(f)])}
    return out
