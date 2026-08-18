"""SEC-48 - the manifest is a contract with the backend, not a log file.

sentinelai-backend reads out/corpus_manifest.json and refuses to start when the
model or revision it names disagrees with the embedder about to query the corpus.
That makes these field names and their presence a cross-repo interface: renaming
"dense_dim", or letting "revision" go back to None, does not break anything here
-- it silently turns the backend's same-model check into a no-op.

The C# side that reads this is FileCorpusManifestSource; the invariant it feeds
is CorpusParity.Check.
"""
from __future__ import annotations

import json

from sentinelai_knowledge import config, manifest as mf
from sentinelai_knowledge.models import make


def _entries():
    return [
        make(id="cwe-502", text="Deserialization of untrusted data." + "x" * 40,
             source="CWE", natural_id="CWE-502", content_type="description",
             cwe_id="CWE-502", routing="both"),
        make(id="attack-t1078", text="Adversaries abuse valid accounts." + "x" * 40,
             source="ATTACK", natural_id="T1078", content_type="description",
             technique_id="T1078", routing="offense"),
    ]


def _build(parity=None, embedding=None):
    return mf.build(
        corpus_version="2026-08-10-1143",
        entries=_entries(),
        source_files={},
        embedding=embedding if embedding is not None else config.DEFAULTS["embedding"],
        scope={},
        stats={},
        parity=parity,
    )


# ---------------------------------------------------------------- the contract
def test_manifest_carries_the_fields_the_backend_reads():
    m = _build()

    assert m["corpus_version"] == "2026-08-10-1143"
    assert "embedding" in m
    assert set(m["embedding"]) >= {"model", "revision", "dense_dim"}, \
        "FileCorpusManifestSource reads these three by name"


def test_the_revision_is_pinned_and_not_none():
    """A None revision passes the backend's check by making it unrunnable.

    CorpusParity reports RevisionNotPinned -- usable, unproven -- rather than
    comparing anything. An upstream re-release under the same model name would
    then sail through, which is the exact failure SEC-48 exists to catch.
    """
    revision = config.DEFAULTS["embedding"]["revision"]

    assert revision, "the corpus revision must be pinned for SEC-48 to mean anything"
    assert len(revision) == 40, f"expected a full git sha, got {revision!r}"
    assert revision == "5617a9f61b028005a4858fdac845db406aefb181"


def test_the_model_matches_what_the_backend_expects():
    assert config.DEFAULTS["embedding"]["model"] == "BAAI/bge-m3"
    assert config.DEFAULTS["embedding"]["dense_dim"] == 1024


# ---------------------------------------------------------------- parity block
def test_parity_norms_are_published_when_the_ingest_measured_them():
    measured = {"backend": "bge", "dim": 1024, "sparse": True,
                "norms": [17.482134, 19.203311, 18.057702],
                "checksum": [1.0, 2.0, 3.0]}

    m = _build(parity=measured)

    assert m["parity"]["norms"] == measured["norms"]
    assert m["parity"]["sparse"] is True


def test_an_ingest_that_measured_no_parity_publishes_an_empty_block_not_a_missing_key():
    """The backend distinguishes "no baseline" from "malformed manifest"."""
    m = _build(parity=None)

    assert m["parity"] == {}
    assert "parity" in m


def test_the_manifest_round_trips_through_json():
    # It crosses a repo boundary as a file, so anything unserialisable is a break.
    m = _build(parity={"norms": [1.5, 2.5], "sparse": True})
    again = json.loads(json.dumps(m))

    assert again["corpus_version"] == m["corpus_version"]
    assert again["parity"]["norms"] == [1.5, 2.5]
    assert again["embedding"]["revision"] == m["embedding"]["revision"]


def test_chunk_counts_survive_alongside_the_parity_block():
    # Guards against the parity addition displacing what was already there.
    m = _build(parity={"norms": [1.0]})

    assert m["chunks"]["total"] == 2
    assert m["chunks"]["by_source"] == {"CWE": 1, "ATTACK": 1}
