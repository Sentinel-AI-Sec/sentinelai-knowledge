"""SEC-07. The ordering trap, over-cleaning, routing completeness."""
import pytest
from sentinelai_knowledge import loaders, preprocess as pp
from sentinelai_knowledge.models import RawEntry, make


def test_clean_removes_cvss_and_urls():
    t = pp.clean("A flaw. CVSS:3.1/AV:N/AC:L/PR:N See https://x.com/a for more.")
    assert "CVSS" not in t and "http" not in t
    assert "A flaw" in t


def test_clean_keeps_link_text_not_target():
    assert pp.clean("See [the advisory](https://x.com/a) now.") == "See the advisory now."


def test_clean_strips_attack_citations():
    assert "Citation" not in pp.clean("Adversaries do X.(Citation: Mandiant 2020)")


def test_over_clean_guard_catches_stubs():
    assert pp.is_over_cleaned("x" * 500, "A flaw allows attackers to.")
    assert not pp.is_over_cleaned("x" * 500, "y" * 400)


# ------------------------------------------------- THE ORDERING TRAP
def test_chunk_before_clean_or_owasp_becomes_one_blob(owasp_dir):
    entries = list(loaders.load_owasp(owasp_dir, ["2021"]))
    correct = list(pp.chunk(entries))
    # 2 prose sections survive; the short "List of Mapped CWEs" is payload,
    # not prose, and is correctly dropped by the min-size guard.
    assert len(correct) >= 2, "chunking on ## headings should split the doc"

    wrong = [RawEntry(e.id, pp.clean(e.text), dict(e.payload)) for e in entries]
    assert len(list(pp.chunk(wrong))) == 1, \
        "cleaning first strips '#', so the chunker has nothing to cut on"
    assert len(correct) > len(list(pp.chunk(wrong)))


def test_chunks_carry_their_section_name(owasp_dir):
    chunks = list(pp.chunk(loaders.load_owasp(owasp_dir, ["2021"])))
    assert {c.payload.get("section") for c in chunks} >= {"Description", "How to Prevent"}


def test_short_records_are_never_chunked(cwe_file):
    entries = list(loaders.load_cwe(cwe_file))
    assert len(list(pp.chunk(entries))) == len(entries)


# ------------------------------------------------- dedupe / route
def test_dedupe_keys_on_entry_id_not_natural_id(cwe_file):
    """CWE emits description AND mitigations sharing one natural_id.
    Deduping on natural_id would silently delete every mitigation chunk."""
    e = list(loaders.load_cwe(cwe_file))
    assert len({x.payload["natural_id"] for x in e}) < len(e)
    assert len(list(pp.dedupe(e))) == len(e)


def test_routing_table_covers_every_emitted_combination(
        cwe_file, attack_file, capec_file, owasp_dir, nvd_dir):
    seen = set()
    for it in (loaders.load_cwe(cwe_file), loaders.load_attack(attack_file),
               loaders.load_capec(capec_file), loaders.load_owasp(owasp_dir),
               loaders.load_nvd(nvd_dir)):
        for e in it:
            seen.add((e.payload["source"], e.payload["content_type"]))
    missing = seen - set(pp.ROUTING_TABLE)
    assert not missing, f"no routing rule for {missing} - those chunks vanish"


def test_route_raises_rather_than_dropping_silently():
    e = make("x-1", "text", "CWE", "CWE-1", content_type="prerequisite")
    with pytest.raises(KeyError):
        list(pp.route([e]))


def test_defensive_content_actually_routes_to_defense(cwe_file, attack_file, capec_file):
    entries = list(loaders.load_cwe(cwe_file)) + list(loaders.load_attack(attack_file)) \
        + list(loaders.load_capec(capec_file))
    routed = list(pp.route(entries))
    defense = [e for e in routed if e.payload["routing"] in ("defense", "both")]
    srcs = {e.payload["source"] for e in defense}
    assert srcs >= {"CWE", "ATTACK", "CAPEC"}, \
        "per-source routing would leave defense with only OWASP"


def test_cve_routes_to_both(nvd_dir):
    e = list(pp.route(loaders.load_nvd(nvd_dir)))[0]
    assert e.payload["routing"] == "both"


# ------------------------------------------------- enrich
def test_cwe_to_capec_to_technique_bridge(cwe_file, capec_file):
    """The path that lets an infra finding with no CVE reach a technique."""
    entries = list(loaders.load_cwe(cwe_file)) + list(loaders.load_capec(capec_file))
    links = pp.build_link_index(entries)
    assert "CAPEC-586" in links["cwe2capec"]["CWE-502"]
    assert links["capec2tech"]["CAPEC-586"] == ["T1059"]


def test_enrichment_gives_a_cve_a_technique(nvd_dir, cwe_file, capec_file):
    entries = list(loaders.load_nvd(nvd_dir)) + list(loaders.load_cwe(cwe_file)) \
        + list(loaders.load_capec(capec_file))
    links = pp.build_link_index(entries)
    out = list(pp.enrich(entries, links))
    cve = next(e for e in out if e.payload.get("cve_id") == "CVE-2023-49076")
    assert cve.payload["capec_ids"] == ["CAPEC-586"]
    assert cve.payload["technique_id"] == "T1059"


# ------------------------------------------------- full pipeline
def test_run_produces_valid_routed_entries(nvd_dir, cwe_file, attack_file,
                                           capec_file, owasp_dir):
    raw = (list(loaders.load_nvd(nvd_dir)) + list(loaders.load_cwe(cwe_file))
           + list(loaders.load_attack(attack_file)) + list(loaders.load_capec(capec_file))
           + list(loaders.load_owasp(owasp_dir, ["2021"])))
    entries, stats = pp.run(raw, corpus_version="test-1")
    assert entries and stats["final"] > 0
    for e in entries:
        e.validate(from_loader=False)
        assert "CVSS:" not in e.text and "http" not in e.text
        assert e.payload["corpus_version"] == "test-1"


def test_no_cvss_or_url_survives_the_pipeline(nvd_dir):
    entries, _ = pp.run(list(loaders.load_nvd(nvd_dir)), "test-1")
    joined = " ".join(e.text for e in entries)
    assert "CVSS:" not in joined and "https://" not in joined


def test_text_stays_readable_after_cleaning(nvd_dir):
    entries, _ = pp.run(list(loaders.load_nvd(nvd_dir)), "test-1")
    e = next(x for x in entries if x.payload["cve_id"] == "CVE-2023-49076")
    assert "deserialization flaw" in e.text and len(e.text) > 40
