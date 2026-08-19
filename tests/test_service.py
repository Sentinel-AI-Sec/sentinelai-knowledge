"""The embedding service's HTTP contract (SEC-22), without loading the model.

WHY STUB THE MODEL. BGE-M3 is 2.2GB and takes minutes to load on CPU. What can go
wrong in this service is not the model - FlagEmbedding is not ours - it is the shape
of what comes back: whether sparse survives as indices/values, whether an absent
lexical half becomes null rather than an empty vector, and whether a wrong-width
vector is refused instead of served. Those are all testable in milliseconds, and
they are the ones that fail silently.

Needs only the light deps:
    pip install fastapi pydantic httpx pytest pyyaml
"""
from __future__ import annotations

import pytest

fastapi_testclient = pytest.importorskip("fastapi.testclient")
from fastapi.testclient import TestClient  # noqa: E402

from service import app as service  # noqa: E402


class StubEmbedder:
    """Stands in for LocalBGEM3, returning the exact shape embed_both returns."""

    def __init__(self, dims=1024, supports_sparse=True, sparse_indices=None):
        self.name = "bge:BAAI/bge-m3"
        self.dims = dims
        self.supports_sparse = supports_sparse
        self._sparse_indices = [6, 2723] if sparse_indices is None else sparse_indices

    def embed_both(self, texts):
        dense = [[0.1] * self.dims for _ in texts]
        sparse = [
            {"indices": list(self._sparse_indices),
             "values": [0.5] * len(self._sparse_indices)}
            for _ in texts
        ]
        return dense, sparse


@pytest.fixture
def client(monkeypatch):
    """A client with the model stubbed and the load cache cleared between tests."""
    monkeypatch.setattr(service, "_model", None)
    monkeypatch.setattr(service, "_model_error", None)
    return TestClient(service.app)


def use(monkeypatch, embedder):
    monkeypatch.setattr(service, "get_embedder", lambda *a, **k: embedder)


# ───────────────────────────────────────────────────────────────────── health
def test_health_answers_without_loading_the_model(client):
    """A cold Space has to answer liveness before the weights are in memory."""
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["model"] == "BAAI/bge-m3"
    assert body["model_loaded"] is False


def test_health_reports_the_revision_the_corpus_was_built_with(client):
    # Read from config/ingest.yaml, not hardcoded here - if the two disagree, the
    # service is serving a different model from the one that indexed the corpus.
    assert client.get("/health").json()["revision"] == \
        "5617a9f61b028005a4858fdac845db406aefb181"


# ───────────────────────────────────────────────────────────────────── embed
def test_embed_returns_dense_and_sparse_in_the_shape_qdrant_wants(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    body = client.post("/embed", json={"texts": ["unsafe deserialization"]}).json()

    assert body["dim"] == 1024
    assert len(body["dense"]) == 1
    assert len(body["dense"][0]) == 1024

    sparse = body["sparse"][0]
    assert sparse["indices"] == [6, 2723]
    assert sparse["values"] == [0.5, 0.5]


def test_embed_handles_several_texts_in_order(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    body = client.post("/embed", json={"texts": ["one", "two", "three"]}).json()

    assert len(body["dense"]) == 3
    assert len(body["sparse"]) == 3


def test_sparse_is_null_not_empty_when_the_backend_has_no_lexical_half(client, monkeypatch):
    """The Azure path. Null makes the caller degrade to dense honestly; an empty
    vector would let it run a hybrid search that matched nothing on one branch and
    reported that it fused two."""
    use(monkeypatch, StubEmbedder(supports_sparse=False))

    body = client.post("/embed", json={"texts": ["anything"]}).json()

    assert body["sparse"] == [None]
    assert len(body["dense"][0]) == 1024


def test_sparse_is_null_when_the_model_produced_no_terms(client, monkeypatch):
    use(monkeypatch, StubEmbedder(sparse_indices=[]))

    assert client.post("/embed", json={"texts": ["anything"]}).json()["sparse"] == [None]


def test_sparse_can_be_declined_by_the_caller(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    body = client.post(
        "/embed", json={"texts": ["anything"], "return_sparse": False}).json()

    assert body["sparse"] == [None]


def test_a_wrong_width_model_is_refused_rather_than_served(client, monkeypatch):
    """The one failure that silently poisons everything downstream: vectors the
    index cannot compare. Serving them produces confident, meaningless scores."""
    use(monkeypatch, StubEmbedder(dims=768))

    response = client.post("/embed", json={"texts": ["anything"]})

    assert response.status_code == 500
    assert "768" in response.json()["detail"]
    assert "1024" in response.json()["detail"]


# ─────────────────────────────────────────────────────────────────── validation
def test_an_empty_text_is_rejected(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    assert client.post("/embed", json={"texts": ["  "]}).status_code == 422


def test_no_texts_at_all_is_rejected(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    assert client.post("/embed", json={"texts": []}).status_code == 422


def test_too_many_texts_is_rejected(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    response = client.post(
        "/embed", json={"texts": ["x"] * (service.MAX_TEXTS + 1)})

    assert response.status_code == 413


def test_an_over_long_text_is_rejected(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    response = client.post(
        "/embed", json={"texts": ["x" * (service.MAX_CHARS + 1)]})

    assert response.status_code == 413


# ─────────────────────────────────────────────────────────────────── parity
def test_parity_returns_what_the_backend_asserts_on(client, monkeypatch):
    """embedder.parity_check's own docstring: "Record these so the C# side can
    assert the same numbers at the boundary (SEC-48)"."""
    use(monkeypatch, StubEmbedder())

    body = client.get("/parity").json()

    assert body["dim"] == 1024
    assert body["sparse"] is True
    assert body["model"] == "BAAI/bge-m3"
    assert body["revision"] == "5617a9f61b028005a4858fdac845db406aefb181"

    # Three probes, so a drifted model shows up in more than one number.
    assert len(body["norms"]) == 3
    assert len(body["checksum"]) == 3


# ─────────────────────────────────────────────────────────────────── loading
def test_a_model_that_cannot_load_answers_503_rather_than_killing_the_server(
        client, monkeypatch):
    """get_embedder calls sys.exit on failure - right for the ingest, fatal for a
    server. It has to become a status code."""
    def explode(*_a, **_k):
        raise SystemExit("FATAL: FlagEmbedding is not installed")

    monkeypatch.setattr(service, "get_embedder", explode)

    response = client.post("/embed", json={"texts": ["anything"]})

    assert response.status_code == 503
    assert "FlagEmbedding" in response.json()["detail"]


def test_a_failed_load_is_not_retried_on_every_request(client, monkeypatch):
    """Retrying a structural failure per request turns one clear error into a slow,
    noisy one - and on a cold Space, into a queue of 2GB load attempts."""
    calls = []

    def explode(*_a, **_k):
        calls.append(1)
        raise SystemExit("FATAL: no model")

    monkeypatch.setattr(service, "get_embedder", explode)

    for _ in range(3):
        assert client.post("/embed", json={"texts": ["x"]}).status_code == 503

    assert len(calls) == 1


def test_warmup_loads_the_model_and_reports_how_long_it_took(client, monkeypatch):
    use(monkeypatch, StubEmbedder())

    body = client.post("/warmup").json()

    assert body["status"] == "ready"
    assert "seconds" in body
    assert client.get("/health").json()["model_loaded"] is True
