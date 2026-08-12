"""SEC-09 - Qdrant collections, routing and upsert.

Two collections because Red needs attacker knowledge and Blue needs
defender knowledge; keeping them apart means each agent searches only what
is relevant.  A chunk routed 'both' is written to both.

Batch size 16 is not arbitrary: one-at-a-time is unusably slow and very
large batches time out.  Retry with backoff because cloud services
occasionally refuse a request, and without it a whole ingest run dies at 90%.
"""
from __future__ import annotations
import os, time, uuid, json
from typing import Iterable

COLLECTIONS = ("offense", "defense")
INDEXED_FIELDS = ["chunk_id", "cve_id", "cwe_id", "capec_id", "technique_id",
                  "source", "severity", "published_year", "routing",
                  "content_type", "owasp_id", "mitigation_id"]
BATCH = 16


def connect(url=None, api_key=None):
    from qdrant_client import QdrantClient
    url = url or os.environ.get("QDRANT_URL")
    api_key = api_key or os.environ.get("QDRANT_API_KEY")
    if not url:
        raise RuntimeError("QDRANT_URL not set. Read it from an environment "
                           "variable or Colab Secrets - never type a key into "
                           "a file you commit.")
    return QdrantClient(url=url, api_key=api_key, timeout=120)


def ensure_collections(client, dim=1024, recreate=False):
    from qdrant_client.models import (VectorParams, Distance, SparseVectorParams,
                                      PayloadSchemaType)
    for name in COLLECTIONS:
        exists = client.collection_exists(name)
        if exists and recreate:
            client.delete_collection(name); exists = False
        if not exists:
            client.create_collection(
                collection_name=name,
                vectors_config={"dense": VectorParams(size=dim, distance=Distance.COSINE)},
                sparse_vectors_config={"sparse": SparseVectorParams()},
                on_disk_payload=True,
            )
            print(f"[store] created collection {name} (dense={dim}, sparse)")
        else:
            info = client.get_collection(name)
            got = info.config.params.vectors["dense"].size
            if got != dim:
                raise RuntimeError(
                    f"FATAL: collection '{name}' has dim {got} but the embedder "
                    f"produces {dim}. SEC-08 and SEC-09 must agree or every "
                    f"write fails. Recreate the collection or fix the model.")
            print(f"[store] collection {name} exists (dim={got})")

        for field in INDEXED_FIELDS:
            try:
                client.create_payload_index(collection_name=name, field_name=field,
                                            field_schema=PayloadSchemaType.KEYWORD
                                            if field != "published_year"
                                            else PayloadSchemaType.INTEGER)
            except Exception:
                pass                 # already indexed


def collections_for(payload) -> list[str]:
    r = payload.get("routing")
    if r == "offense":
        return ["offense"]
    if r == "defense":
        return ["defense"]
    return ["offense", "defense"]


def _point(row, collection):
    from qdrant_client.models import PointStruct, SparseVector
    # Deterministic id from (chunk id, collection) so re-running is an update,
    # not a duplicate. This is what makes upsert genuinely idempotent.
    pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection}/{row['id']}"))
    payload = dict(row["payload"]); payload["chunk_id"] = row["id"]
    payload["text"] = row["text"]
    return PointStruct(
        id=pid,
        vector={"dense": row["dense"],
                "sparse": SparseVector(indices=row["sparse_indices"],
                                       values=row["sparse_values"])},
        payload=payload)


def _upsert_with_backoff(client, collection, points, attempts=5):
    for i in range(attempts):
        try:
            client.upsert(collection_name=collection, points=points, wait=True)
            return
        except Exception as e:
            wait = 2 ** i
            print(f"[store] upsert failed ({type(e).__name__}: {e}); "
                  f"retry {i+1}/{attempts} in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"upsert to {collection} failed after {attempts} attempts")


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.done = set()
        if os.path.exists(path):
            self.done = {l.strip() for l in open(path) if l.strip()}
        self._f = open(path, "a")

    def mark(self, keys):
        for k in keys:
            self._f.write(k + "\n")
            self.done.add(k)
        self._f.flush()


def upsert_all(client, rows: Iterable[dict], checkpoint_path,
               batch=BATCH, dim=1024):
    ck = Checkpoint(checkpoint_path)
    buffers = {c: [] for c in COLLECTIONS}
    keys = {c: [] for c in COLLECTIONS}
    counts = {c: 0 for c in COLLECTIONS}
    skipped = 0

    def flush(c):
        if buffers[c]:
            _upsert_with_backoff(client, c, buffers[c])
            ck.mark(keys[c]); counts[c] += len(buffers[c])
            buffers[c].clear(); keys[c].clear()

    for row in rows:
        if len(row["dense"]) != dim:
            raise RuntimeError(f"{row['id']}: vector dim {len(row['dense'])} != {dim}")
        for c in collections_for(row["payload"]):
            key = f"{c}/{row['id']}"
            if key in ck.done:
                skipped += 1
                continue
            buffers[c].append(_point(row, c)); keys[c].append(key)
            if len(buffers[c]) >= batch:
                flush(c)
                if (counts[c] // batch) % 25 == 0:
                    print(f"[store] {c}: {counts[c]} points")
    for c in COLLECTIONS:
        flush(c)

    print(f"[store] upserted offense={counts['offense']} defense={counts['defense']} "
          f"(skipped {skipped} already done)")
    return {"offense": counts["offense"], "defense": counts["defense"],
            "skipped": skipped}


def verify_exact_filter(client, collection, field, value, limit=3):
    """No vector search at all. If this returns the right record instantly,
    the payload indexes work."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    hits, _ = client.scroll(
        collection_name=collection,
        scroll_filter=Filter(must=[FieldCondition(key=field,
                                                  match=MatchValue(value=value))]),
        limit=limit, with_payload=True)
    return [{"chunk_id": h.payload.get("chunk_id"),
             "source": h.payload.get("source"),
             "title": h.payload.get("title")} for h in hits]


def counts_by_source(client, collection):
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    out = {}
    for src in ("NVD", "CWE", "ATTACK", "CAPEC", "OWASP"):
        out[src] = client.count(
            collection_name=collection,
            count_filter=Filter(must=[FieldCondition(key="source",
                                                     match=MatchValue(value=src))]),
            exact=True).count
    out["_total"] = client.count(collection_name=collection, exact=True).count
    return out
