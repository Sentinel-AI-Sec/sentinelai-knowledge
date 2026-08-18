"""Query-time embedding service - the CPU half of the same-model rule (SEC-22).

WHAT THIS IS. A black box over the model Pipeline A already used. The corpus was
indexed with BGE-M3 on GPU; queries have to be embedded with the SAME model or the
cosine scores are meaningless AND NO ERROR APPEARS. This serves that model over
HTTP so the C# backend never has to load it.

WHAT IT IS NOT. A second definition of "the model". It imports
sentinelai_knowledge.embedder and reads config/ingest.yaml - the same code and the
same values the ingest used. If it reimplemented encode(), the two halves could
drift and the only symptom would be quietly worse retrieval.

THE ENDPOINTS.
    GET  /health   liveness, and whether the model is loaded yet
    POST /embed    texts -> dense + sparse, the exact shape embed_both returns
    GET  /parity   embedder.parity_check() - the numbers the C# side asserts on

Run it locally:
    pip install -e ".[embed]" -r service/requirements.txt
    uvicorn service.app:app --port 7860

Or deploy it free on a HuggingFace Space - see service/README.md.
"""
from __future__ import annotations

import os
import secrets
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from sentinelai_knowledge import config as cfg_mod
from sentinelai_knowledge.embedder import get_embedder, parity_check

# ─────────────────────────────────────────────────────────────────────── config
# The service reads the same file the ingest read. Hardcoding the model here would
# be a second source of truth for the one value that must not disagree.
CONFIG_PATH = os.environ.get("SENTINELAI_CONFIG", "config/ingest.yaml")
_CFG = cfg_mod.load(CONFIG_PATH)["embedding"]

MODEL = _CFG.get("model", "BAAI/bge-m3")
REVISION = _CFG.get("revision")
DENSE_DIM = int(_CFG.get("dense_dim", 1024))

# Longest query we will embed. SEC-21 caps a query's description at 240 characters,
# so this is generous headroom rather than a real limit.
MAX_TEXTS = int(os.environ.get("SENTINELAI_MAX_TEXTS", "32"))
MAX_CHARS = int(os.environ.get("SENTINELAI_MAX_CHARS", "4000"))

# Shared secret the caller must present. Unset means no authentication, which keeps a
# local `uvicorn service.app:app` and the test suite working exactly as before.
#
# It exists because this service is reachable from the public internet once it is
# deployed with external ingress, and it has no other protection: /embed will happily
# drive 2 vCPU for anyone who finds the URL. IP allowlisting was the first choice and is
# not usable behind carrier-grade NAT, where the caller's public address is drawn from a
# pool and changes between connections.
#
# The backend already sends this: HttpQueryEmbedder puts Knowledge:Embedder:ApiKey into an
# Authorization: Bearer header on every request, so nothing changes on that side.
API_KEY = os.environ.get("EMBEDDER_API_KEY", "").strip()

# /health is deliberately exempt. Container Apps probes it without credentials, and a
# probe that 401s is read as an unhealthy container and restarted forever. It discloses
# the model name and whether the weights are loaded - nothing worth a token.
OPEN_PATHS = frozenset({"/health"})

app = FastAPI(
    title="SentinelAI query embedder",
    description="BGE-M3 at query time, matching the model that indexed the corpus.",
    version="1.0.0",
)


@app.middleware("http")
async def require_bearer_token(request, call_next):
    """Rejects unauthenticated callers when API_KEY is set. A no-op when it is not."""
    if API_KEY and request.url.path not in OPEN_PATHS:
        scheme, _, token = request.headers.get("authorization", "").partition(" ")

        # compare_digest rather than ==: a plain comparison returns as soon as two bytes
        # differ, which leaks the shared secret one character at a time to anyone willing
        # to time the responses.
        if scheme.lower() != "bearer" or not secrets.compare_digest(token, API_KEY):
            return JSONResponse(
                {"detail": "missing or invalid bearer token"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )

    return await call_next(request)

# ──────────────────────────────────────────────────────────────── model loading
# Loaded once, lazily, behind a lock.
#
# Lazily because a free Space gets killed if it does not bind its port quickly, and
# loading 2.2GB of weights on a cold CPU takes longer than that window. Binding
# first and loading on the first real request is what keeps the container alive.
#
# Behind a lock because two requests arriving during a cold start would otherwise
# both load the model, and the second one would OOM a 16GB box.
_model = None
_model_error: str | None = None
_lock = threading.Lock()


def embedder():
    """The loaded embedder, loading it on first use. Raises if it cannot load."""
    global _model, _model_error

    if _model is not None:
        return _model

    with _lock:
        if _model is not None:
            return _model
        if _model_error is not None:
            # Do not retry a load that already failed for a structural reason - a
            # missing dependency will not fix itself, and retrying it per request
            # turns one clear error into a slow, noisy one.
            raise HTTPException(status_code=503, detail=_model_error)

        t0 = time.time()
        print(f"[embedder] loading {MODEL} (revision={REVISION}) ...", flush=True)
        try:
            _model = get_embedder("bge", model=MODEL, revision=REVISION, dims=DENSE_DIM)
        except SystemExit as e:
            # get_embedder calls sys.exit on failure - deliberately, so the ingest
            # dies rather than falling back. A server must not exit, so it is
            # converted here into a 503 that says the same thing.
            _model_error = f"embedder failed to load: {e}"
            print(f"[embedder] FATAL: {_model_error}", flush=True)
            raise HTTPException(status_code=503, detail=_model_error) from e

        print(f"[embedder] ready in {time.time() - t0:.1f}s", flush=True)
        return _model


# ───────────────────────────────────────────────────────────────────── contracts
class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, description="Query strings to embed.")
    return_sparse: bool = Field(
        True,
        description="Ask for the lexical half. Set false to skip it; the dense half is always returned.",
    )


class SparseVector(BaseModel):
    """BGE-M3's lexical weights, already keyed by the model's own token ids.

    This is exactly what Qdrant wants as a sparse vector, and exactly what the
    ingest wrote - embed_both produces this shape, so nothing is translated here.
    """

    indices: list[int]
    values: list[float]


class EmbedResponse(BaseModel):
    model: str
    revision: str | None
    dim: int
    dense: list[list[float]]
    # Null per text when the backend has no lexical half, rather than an empty
    # vector: an empty sparse prefetch matches nothing, so a caller that treated
    # empty as "sparse present" would run a hybrid search that silently found only
    # half of what it reported.
    sparse: list[SparseVector | None]


# ────────────────────────────────────────────────────────────────────── endpoints
@app.get("/health")
def health():
    """Liveness. Never loads the model, so it stays fast during a cold start."""
    return {
        "status": "ok",
        "model": MODEL,
        "revision": REVISION,
        "dim": DENSE_DIM,
        "model_loaded": _model is not None,
        "load_error": _model_error,
    }


@app.post("/warmup")
def warmup():
    """Forces the model to load. Call this after waking a sleeping Space.

    Without it the first real query pays the whole cold start, which on free CPU is
    minutes rather than seconds - long enough that a caller with a normal timeout
    reads it as the service being down.
    """
    t0 = time.time()
    emb = embedder()
    emb.embed_both(["warmup"])
    return {"status": "ready", "seconds": round(time.time() - t0, 1)}


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    """Embeds query text. Dense always; sparse when the backend has it."""
    if len(req.texts) > MAX_TEXTS:
        raise HTTPException(
            status_code=413,
            detail=f"{len(req.texts)} texts exceeds the {MAX_TEXTS} per-request cap.",
        )

    for i, text in enumerate(req.texts):
        if not text or not text.strip():
            raise HTTPException(status_code=422, detail=f"texts[{i}] is empty.")
        if len(text) > MAX_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"texts[{i}] is {len(text)} chars, over the {MAX_CHARS} cap.",
            )

    emb = embedder()
    dense, sparse = emb.embed_both(req.texts)

    # Guard the one thing that silently poisons everything downstream. embed_both
    # cannot return the wrong width unless the loaded model is not the configured
    # one, and that is precisely the case worth refusing to serve.
    if dense and len(dense[0]) != DENSE_DIM:
        raise HTTPException(
            status_code=500,
            detail=(
                f"model produced {len(dense[0])}-dim vectors but the corpus was built "
                f"at {DENSE_DIM}. Refusing to serve vectors the index cannot compare."
            ),
        )

    if not req.return_sparse or not emb.supports_sparse:
        return EmbedResponse(
            model=emb.name, revision=REVISION, dim=DENSE_DIM,
            dense=dense, sparse=[None] * len(req.texts),
        )

    out: list[SparseVector | None] = []
    for s in sparse:
        idx = s.get("indices") or []
        out.append(SparseVector(indices=idx, values=s.get("values") or []) if idx else None)

    return EmbedResponse(
        model=emb.name, revision=REVISION, dim=DENSE_DIM, dense=dense, sparse=out,
    )


@app.get("/parity")
def parity():
    """The same-model assertion, as embedder.parity_check() already defines it.

    Its own docstring says why this exists: "Index time runs on GPU, query time will
    run on CPU. Record these so the C# side can assert the same numbers at the
    boundary (SEC-48)."

    Run it once during ingest, store the result, and have the backend compare on
    startup. Matching norms and checksums are evidence the two halves are the same
    model; a matching dimension alone is not - plenty of models are 1024-wide.
    """
    emb = embedder()
    result = parity_check(emb, dim=DENSE_DIM)
    result["model"] = MODEL
    result["revision"] = REVISION
    return result
