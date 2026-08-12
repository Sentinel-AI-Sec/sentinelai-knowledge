"""The one shape every loader emits.  (SEC-06)

Why a dataclass and not the dict the brief shows: a dict accepts
payload["cwe"] when you meant payload["cwe_id"] without complaint, and you
find out three stages later when nothing matches.  validate() turns that
into an error at the moment it happens.
"""
from dataclasses import dataclass, field
from typing import Any, Dict

VALID_SOURCES = {"NVD", "CWE", "ATTACK", "CAPEC", "OWASP"}
VALID_CONTENT = {"description", "mitigation", "detection", "prerequisite", "guidance"}
VALID_ROUTING = {"offense", "defense", "both"}


class EntryError(ValueError):
    pass


@dataclass(slots=True)
class RawEntry:
    id: str                      # 'cve-2024-21907', 'cwe-502-mitigations'
    text: str                    # <- THE ONLY THING THAT EVER GETS EMBEDDED
    payload: Dict[str, Any]      # <- never embedded. every code, id, number

    # ---------------------------------------------------------------- checks
    def validate(self, *, from_loader: bool = True) -> "RawEntry":
        e = []
        if not self.id:
            e.append("id is empty")
        elif self.id != self.id.lower():
            e.append(f"id must be lowercase: {self.id!r}")

        if not self.text or not self.text.strip():
            e.append("text is empty")

        p = self.payload
        if p.get("source") not in VALID_SOURCES:
            e.append(f"payload.source={p.get('source')!r} not in {sorted(VALID_SOURCES)}")
        if not p.get("natural_id"):
            e.append("payload.natural_id missing")
        if p.get("content_type") not in VALID_CONTENT:
            e.append(f"payload.content_type={p.get('content_type')!r} invalid")

        # Routing is POLICY. It belongs in one file (preprocess.route), not
        # scattered across five loaders. A loader that sets it is a bug.
        if from_loader and "routing" in p:
            e.append("loaders must not set payload.routing - that is SEC-07's job")
        if not from_loader and p.get("routing") not in VALID_ROUTING:
            e.append(f"payload.routing={p.get('routing')!r} invalid")

        if e:
            raise EntryError(f"{self.id}: " + "; ".join(e))
        return self

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "payload": self.payload}


def make(id: str, text: str, source: str, natural_id: str,
         content_type: str = "description", **payload) -> RawEntry:
    """Small constructor so loaders can't forget the mandatory payload keys."""
    pl = {"source": source, "natural_id": natural_id, "content_type": content_type}
    pl.update({k: v for k, v in payload.items() if v not in (None, [], "")})
    return RawEntry(id=id.lower(), text=(text or "").strip(), payload=pl)
