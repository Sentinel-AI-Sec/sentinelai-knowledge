"""SEC-08 - embedding, with the same-model rule enforced loudly.

THE RULE: the model that stores the knowledge must be the model that later
searches it. Different models produce numbers that mean different things, so
comparing them gives meaningless results AND NO ERROR APPEARS. Everything
looks fine while the search results are silently garbage.

BACKENDS. The design says production moves to Azure text-embedding-3-large.
That swap is a config value, not a rewrite - every backend implements the
same two methods, so nothing downstream knows which one ran.

    backend: "bge"    -> BGE-M3 local, 1024 dims, dense + native sparse
    backend: "azure"  -> text-embedding-3-large, 3072 dims, dense only

THERE IS NO OFFLINE / DEMO / BAG-OF-WORDS BACKEND, AND THERE NEVER WILL BE.
A toy embedder that "keeps things running" would silently index the whole
corpus at the wrong dimension in a shape that looks fine. That failure mode
already cost this project a week. get_embedder() raises. It does not cope.
"""
from __future__ import annotations
import os, sys, json, glob, time

EXPECTED_MODEL = "BAAI/bge-m3"
EXPECTED_DIM = 1024


class EmbedderError(RuntimeError):
    pass


# ───────────────────────────────────────────────────────────────── backends
class Embedder:
    name: str = "abstract"
    dims: int = 0
    supports_sparse: bool = False

    def embed_both(self, texts: list[str]):
        """-> (dense: list[list[float]], sparse: list[dict|None])"""
        raise NotImplementedError

    def embed_one(self, text: str) -> list[float]:
        return self.embed_both([text])[0][0]


class LocalBGEM3(Embedder):
    supports_sparse = True

    def __init__(self, model=EXPECTED_MODEL, revision=None, dims=EXPECTED_DIM,
                 use_fp16=False, device=None):
        try:
            from FlagEmbedding import BGEM3FlagModel
        except Exception as e:
            raise EmbedderError(
                f"FlagEmbedding is not installed ({e}).\n"
                f"    pip install FlagEmbedding\n"
                f"    DO NOT substitute another embedder.") from e
        kw = {"use_fp16": use_fp16}
        if revision:
            kw["revision"] = revision
        if device:
            kw["devices"] = device
        try:
            self._m = BGEM3FlagModel(model, **kw)
        except Exception as e:
            raise EmbedderError(
                f"could not load {model} (revision={revision}). "
                f"Fix the environment and re-run. Error: {e}") from e
        self.name = f"bge:{model}"
        self.dims = dims
        self.revision = revision
        self.use_fp16 = use_fp16

    def embed_both(self, texts):
        out = self._m.encode(list(texts), batch_size=len(texts),
                             return_dense=True, return_sparse=True)
        dense = [[float(x) for x in v] for v in out["dense_vecs"]]
        sparse = []
        for lw in (out.get("lexical_weights") or [{}] * len(texts)):
            idx = [int(k) for k, w in lw.items() if w > 0]
            val = [float(w) for w in lw.values() if w > 0]
            sparse.append({"indices": idx, "values": val} if idx else
                          {"indices": [], "values": []})
        return dense, sparse


class AzureOpenAI(Embedder):
    """Production path. Dense only - Azure has no sparse, so hybrid retrieval
    would need a separate sparse model (Qdrant's hosted BM25 is the obvious
    candidate). Switching here means recreating the collections at 3072."""
    supports_sparse = False

    def __init__(self, deployment="text-embedding-3-large", dims=3072, **_):
        try:
            from openai import AzureOpenAI as _Az
        except Exception as e:
            raise EmbedderError(f"openai package not installed ({e})") from e
        for var in ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"):
            if not os.environ.get(var):
                raise EmbedderError(f"{var} not set")
        self._c = _Az(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                      api_version=os.environ.get("AZURE_OPENAI_API_VERSION",
                                                 "2024-02-01"),
                      azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"])
        self._dep = deployment
        self.name = f"azure:{deployment}"
        self.dims = dims

    def embed_both(self, texts):
        r = self._c.embeddings.create(model=self._dep, input=list(texts))
        dense = [d.embedding for d in r.data]
        return dense, [{"indices": [], "values": []} for _ in texts]


BACKENDS = {"bge": LocalBGEM3, "azure": AzureOpenAI}


def get_embedder(backend="bge", **kw) -> Embedder:
    """Fail loud. There is no fallback and no default that quietly works."""
    if backend not in BACKENDS:
        sys.exit(f"FATAL: unknown embedding backend {backend!r}. "
                 f"Valid: {sorted(BACKENDS)}. There is deliberately no "
                 f"offline/demo backend.")
    try:
        emb = BACKENDS[backend](**kw)
    except EmbedderError as e:
        sys.exit(f"FATAL: {e}\n       Stopping rather than falling back. A loud "
                 f"crash costs an hour; a silent fallback costs a week.")

    # Prove it is really what we asked for. A name is not evidence.
    probe = emb.embed_both(["dimension probe"])[0][0]
    if len(probe) != emb.dims:
        sys.exit(f"FATAL: {emb.name} declares {emb.dims} dims but produced "
                 f"{len(probe)}. Wrong model - stopping before it poisons "
                 f"the corpus.")
    print(f"[embedder] {emb.name}  dims={emb.dims}  sparse={emb.supports_sparse}")
    return emb


def load_model(model_name=EXPECTED_MODEL, revision=None, dim=EXPECTED_DIM,
               use_fp16=False, device=None):
    """Kept so existing cells keep working. Delegates to get_embedder."""
    return get_embedder("bge", model=model_name, revision=revision, dims=dim,
                        use_fp16=use_fp16, device=device)


# ───────────────────────────────────────────────────────────────── sharding
def done_ids(out_dir: str) -> set:
    import pyarrow.parquet as pq
    ids = set()
    for f in sorted(glob.glob(os.path.join(out_dir, "part_*.parquet"))):
        try:
            ids.update(pq.read_table(f, columns=["id"]).column("id").to_pylist())
        except Exception:
            print(f"[embedder] shard unreadable, ignoring: {f}")
    return ids


def _write_shard(out_dir, index, rows):
    import pyarrow as pa, pyarrow.parquet as pq
    tbl = pa.table({
        "id": [r["id"] for r in rows],
        "text": [r["text"] for r in rows],
        "dense": [r["dense"] for r in rows],
        "sparse_indices": [r["sparse_indices"] for r in rows],
        "sparse_values": [r["sparse_values"] for r in rows],
        "payload": [json.dumps(r["payload"]) for r in rows],
    })
    tmp = os.path.join(out_dir, f".part_{index:04d}.tmp")
    final = os.path.join(out_dir, f"part_{index:04d}.parquet")
    pq.write_table(tbl, tmp)
    os.replace(tmp, final)      # atomic: never leave a half-written shard
    return final


def embed_corpus(entries, out_dir, model=None, batch_size=8, shard_every=2000,
                 revision=None, use_fp16=False, model_name=EXPECTED_MODEL,
                 dim=EXPECTED_DIM, backend="bge"):
    os.makedirs(out_dir, exist_ok=True)
    already = done_ids(out_dir)
    todo = [e for e in entries if e.id not in already]
    print(f"[embedder] {len(entries)} chunks, {len(already)} already embedded, "
          f"{len(todo)} to do")
    if not todo:
        return {"embedded": 0, "skipped": len(already),
                "shards": len(glob.glob(os.path.join(out_dir, 'part_*.parquet')))}

    emb = model or get_embedder(backend, model=model_name, revision=revision,
                                dims=dim, use_fp16=use_fp16)
    if emb.dims != dim:
        sys.exit(f"FATAL: embedder produces {emb.dims} dims but the config says "
                 f"{dim}. SEC-08 and SEC-09 must agree or every write fails.")

    shard_no = len(glob.glob(os.path.join(out_dir, "part_*.parquet")))
    buf, n, t0 = [], 0, time.time()

    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        dense, sparse = emb.embed_both([e.text for e in batch])
        for e, d, s in zip(batch, dense, sparse):
            buf.append({"id": e.id, "text": e.text, "dense": d,
                        "sparse_indices": s["indices"],
                        "sparse_values": s["values"], "payload": e.payload})
        n += len(batch)
        if len(buf) >= shard_every:
            _write_shard(out_dir, shard_no, buf); shard_no += 1; buf = []
            rate = n / max(time.time() - t0, 1e-9)
            print(f"[embedder] {n}/{len(todo)}  {rate:.1f}/s  "
                  f"eta {(len(todo)-n)/max(rate,1e-9)/60:.0f}m -> shard {shard_no-1}")

    if buf:
        _write_shard(out_dir, shard_no, buf); shard_no += 1
    print(f"[embedder] done: {n} embedded in {(time.time()-t0)/60:.1f}m")
    return {"embedded": n, "skipped": len(already), "shards": shard_no}


def iter_embedded(out_dir):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(out_dir, "part_*.parquet"))):
        for r in pq.read_table(f).to_pylist():
            r["payload"] = json.loads(r["payload"])
            yield r


def parity_check(emb, dim=None):
    """Index time runs on GPU, query time will run on CPU. Record these so the
    C# side can assert the same numbers at the boundary (SEC-48)."""
    import math
    probes = ["deserialization of untrusted data",
              "CVE-2021-44228 remote code execution",
              "overly permissive IAM policy on an S3 bucket"]
    v, _ = emb.embed_both(probes)
    return {"backend": emb.name, "dim": len(v[0]),
            "sparse": emb.supports_sparse,
            "norms": [round(math.sqrt(sum(x * x for x in r)), 6) for r in v],
            "checksum": [round(float(sum(r)), 4) for r in v]}
