# Query-time embedding service

BGE-M3 over HTTP, so the C# backend never loads a model and query-time vectors come
from the same model that indexed the corpus.

**It is not a second definition of the model.** It imports
`sentinelai_knowledge.embedder` and reads `config/ingest.yaml` — the same code and the
same values the ingest used. That is the whole point: if it reimplemented `encode()`,
the two halves could drift and the only symptom would be quietly worse retrieval.

---

## The endpoints

| | |
|---|---|
| `GET /health` | Liveness. Never loads the model, so it answers during a cold start. |
| `POST /warmup` | Forces the load. Call after waking a sleeping Space. |
| `POST /embed` | `{"texts": [...], "return_sparse": true}` → dense + sparse |
| `GET /parity` | `embedder.parity_check()` — the numbers the backend asserts on |
| `GET /docs` | Swagger, free with FastAPI |

`/health` is the only endpoint that never requires a token — Container Apps probes it
without credentials, and a probe that 401s reads as an unhealthy container and gets
restarted forever.

---

## Authentication

Set `EMBEDDER_API_KEY` and every endpoint except `/health` requires
`Authorization: Bearer <that value>`. Leave it unset and the service is open, which is
what a local `uvicorn service.app:app` and the test suite expect.

It matters because nothing else protects this service. Deployed with external ingress,
`/embed` will drive 2 vCPU for anyone who finds the URL. IP allowlisting was tried first
and does not survive carrier-grade NAT, where the public address comes from a pool and
changes between connections.

The backend needs no code change to use it: `HttpQueryEmbedder` already sends
`Knowledge:Embedder:ApiKey` as a bearer token on every request. Set the two to the same
value.

```bash
curl -s -H "Authorization: Bearer $EMBEDDER_API_KEY" https://<host>/parity
```

`/embed` returns exactly what `embed_both` produces:

```json
{
  "model": "bge:BAAI/bge-m3",
  "dim": 1024,
  "dense":  [[0.013, -0.041, ...]],
  "sparse": [{"indices": [6, 2723, 43], "values": [0.21, 0.34, 0.08]}]
}
```

`sparse` is `null` per text when the backend has no lexical half — never an empty
vector. An empty sparse prefetch matches nothing, so a caller treating empty as
"sparse present" would run a hybrid search that silently found half of what it
reported.

---

## Run it locally

```bash
cd "D:/ITI PD recources/SentinelAI/sentinelai-knowledge" && docker build -t sentinelai-embedder .
```

```bash
docker run --rm -p 7860:7860 sentinelai-embedder
```

Then:

```bash
curl -s -X POST http://localhost:7860/embed -H "Content-Type: application/json" -d "{\"texts\":[\"unsafe deserialization of untrusted data\"]}" | head -c 400
```

Without Docker:

```bash
pip install -e ".[embed]" -r service/requirements.txt && uvicorn service.app:app --port 7860
```

> The first build downloads ~2.2 GB of weights and a CPU torch wheel. Pass
> `--build-arg PRELOAD_MODEL=false` to skip baking the model in and download it on
> first request instead — faster to build, slower to first answer.

---

## Deploy it free on a HuggingFace Space

Free tier: **CPU basic, 2 vCPU, 16 GB RAM, 50 GB disk.** No card. BGE-M3 is ~2.2 GB,
so it fits comfortably.

**1.** Create the Space at <https://huggingface.co/new-space> — pick **Docker** as the
SDK and **blank** as the template. Choose **private** unless you want the endpoint to
be world-callable.

**2.** Add the Spaces frontmatter. Spaces reads configuration from the YAML block at
the top of `README.md`, so the repo's root README needs this above its existing
content:

```yaml
---
title: SentinelAI Embedder
emoji: 🔎
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---
```

**3.** Push. A Space is just a git repo:

```bash
git remote add space https://huggingface.co/spaces/<your-user>/sentinelai-embedder
```

```bash
git push space main
```

The build takes 10–20 minutes the first time — most of it the torch wheel and the
model download.

**4.** Check it:

```bash
curl -s https://<your-user>-sentinelai-embedder.hf.space/health
```

A **private** Space needs a token:

```bash
curl -s -H "Authorization: Bearer $HF_TOKEN" https://<your-user>-sentinelai-embedder.hf.space/health
```

---

## Three things to know before relying on it

**Free Spaces sleep after ~48 hours idle.** Waking one costs a container start plus a
model load — a minute or two on CPU. The backend should call `/warmup` at startup and
allow a generous first-call timeout, or the first scan after a quiet weekend reads as
an outage. Warm queries are ~0.1–0.5 s for short text.

**Query text leaves your machine.** Worth naming in a security product. What actually
goes over the wire is a SEC-21 query string, which has already had raw code, SARIF,
file paths and line numbers stripped — so it is a sanitised weakness description, not
scanner output. If that is still not acceptable, run the same image locally: it is the
same Dockerfile, and nothing leaves.

**A matching dimension is not evidence of a matching model.** Plenty of models are
1024-wide. That is what `/parity` is for — run `parity_check()` once during ingest,
store the result, and have the backend compare norms and checksums on startup.
Matching numbers are evidence the two halves are the same model.

---

## Recording the parity baseline

During (or right after) an ingest, on the machine that embedded the corpus:

```bash
python -c "from sentinelai_knowledge.embedder import get_embedder, parity_check; import json; print(json.dumps(parity_check(get_embedder('bge', model='BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', dims=1024)), indent=2))"
```

Keep that JSON next to the corpus. `GET /parity` on this service returns the same
shape, and the two should agree on `dim`, `norms` and `checksum`. Small float drift
between GPU and CPU is expected — the norms are what matter, and they should match to
roughly 4 decimal places. A different *model* moves them far more than that.
