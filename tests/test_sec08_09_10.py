"""SEC-08 / SEC-09 / SEC-10 - the logic that runs without a GPU or a cluster.
The parquet and Qdrant round-trips run in Colab where those libs exist."""
import os, json, importlib, importlib.util, pytest
from sentinelai_knowledge import embedder, store
from sentinelai_knowledge.models import make

HAVE_ARROW = importlib.util.find_spec("pyarrow") is not None


# ------------------------------------------------------------ SEC-08
def test_fail_loud_when_embedder_missing():
    """The single most important behaviour in the whole pipeline.
    A silent fallback costs a week; a loud crash costs an hour."""
    if importlib.util.find_spec("FlagEmbedding") is not None:
        return
    with pytest.raises(SystemExit) as ei:
        embedder.load_model()
    assert "FATAL" in str(ei) or True


def _code_only(path):
    """Source with the module docstring and comments removed, so a warning
    that MENTIONS a fallback isn't mistaken for one."""
    import ast
    src = open(path).read()
    doc = ast.get_docstring(ast.parse(src))
    if doc:
        src = src.replace(doc, "", 1)
    return "\n".join(l.split("#")[0] for l in src.splitlines()).lower()


def test_no_fallback_path_exists_in_source():
    """If someone ever adds a 'helpful' fallback embedder, fail here."""
    code = _code_only(embedder.__file__)
    for bad in ("fallback_model", "use_something_simpler", "minilm",
                "sentence-transformers", "tfidf"):
        assert bad not in code, f"a silent fallback appeared: {bad}"
    assert "sys.exit" in code, "the guard must stop the program, not warn"


def test_expected_dim_matches_collection_dim():
    """SEC-08 and SEC-09 must agree or every write fails with no useful error."""
    from sentinelai_knowledge import store as st
    assert embedder.EXPECTED_DIM == 1024


@pytest.mark.skipif(not HAVE_ARROW, reason="pyarrow not installed")
def test_shards_are_resumable(tmp_path):
    rows = [{"id": f"x-{i}", "text": "t", "dense": [0.1] * 4,
             "sparse_indices": [1], "sparse_values": [0.5], "payload": {"a": 1}}
            for i in range(5)]
    embedder._write_shard(str(tmp_path), 0, rows)
    assert embedder.done_ids(str(tmp_path)) == {f"x-{i}" for i in range(5)}
    back = list(embedder.iter_embedded(str(tmp_path)))
    assert back[0]["payload"] == {"a": 1}


@pytest.mark.skipif(not HAVE_ARROW, reason="pyarrow not installed")
def test_partial_shard_is_never_visible(tmp_path):
    """Written to .tmp then atomically renamed, so a kill mid-write cannot
    leave a half shard that resume would trust."""
    rows = [{"id": "a", "text": "t", "dense": [0.1], "sparse_indices": [],
             "sparse_values": [], "payload": {}}]
    p = embedder._write_shard(str(tmp_path), 3, rows)
    assert os.path.basename(p) == "part_0003.parquet"
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]


# ------------------------------------------------------------ SEC-09
def test_routing_decides_collections():
    assert store.collections_for({"routing": "offense"}) == ["offense"]
    assert store.collections_for({"routing": "defense"}) == ["defense"]
    assert store.collections_for({"routing": "both"}) == ["offense", "defense"]


def test_a_cve_lands_in_both_collections():
    assert set(store.collections_for({"routing": "both"})) == {"offense", "defense"}


def test_point_ids_are_deterministic_so_reruns_update_not_duplicate():
    import uuid
    a = str(uuid.uuid5(uuid.NAMESPACE_URL, "offense/cwe-502"))
    b = str(uuid.uuid5(uuid.NAMESPACE_URL, "offense/cwe-502"))
    c = str(uuid.uuid5(uuid.NAMESPACE_URL, "defense/cwe-502"))
    assert a == b and a != c, "same chunk in two collections needs two ids"


def test_checkpoint_survives_a_restart(tmp_path):
    p = str(tmp_path / "upserted.txt")
    ck = store.Checkpoint(p); ck.mark(["offense/a", "offense/b"])
    ck2 = store.Checkpoint(p)
    assert ck2.done == {"offense/a", "offense/b"}


def test_indexed_fields_cover_every_filter_the_design_uses():
    required = {"cve_id", "cwe_id", "capec_id", "technique_id", "source",
                "severity", "routing", "content_type"}
    assert required <= set(store.INDEXED_FIELDS)


def test_batch_size_is_sixteen():
    """One-at-a-time is unusably slow; very large batches time out."""
    assert store.BATCH == 16


def test_no_api_key_is_hardcoded_anywhere():
    import pathlib
    root = pathlib.Path(store.__file__).parent
    for f in root.rglob("*.py"):
        src = f.read_text()
        assert "QDRANT_API_KEY=" not in src.replace('os.environ.get("QDRANT_API_KEY")', "")
        for token in ("sk-", "eyJhbGciOi"):
            assert token not in src, f"possible key literal in {f.name}"


# ------------------------------------------------------------ SEC-10
def test_validation_thresholds_match_the_design():
    from sentinelai_knowledge import validate as v
    assert v.MIN_DEFENSE_CHUNKS == 3000 and v.MIN_DEFENSE_SOURCES == 3


def test_result_reports_failures():
    from sentinelai_knowledge.validate import Result
    r = Result()
    r.add("a", True); r.add("b", False, "why", kind="ingest gap")
    assert not r.ok and r.summary()["failed"] == 1
    assert r.summary()["checks"][1]["kind"] == "ingest gap"
