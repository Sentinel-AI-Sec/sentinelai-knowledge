"""SEC-06. Each test pins one bug that produces NO error at runtime."""
import pytest
from sentinelai_knowledge import loaders
from sentinelai_knowledge.loaders import capec as capec_mod, attack as attack_mod
from sentinelai_knowledge.models import EntryError


# ---------------------------------------------------------------- bug 1
def test_capec_deprecation_uses_its_own_field(capec_file):
    entries = list(loaders.load_capec(capec_file))
    ids = {e.payload["capec_id"] for e in entries}
    assert "CAPEC-999" not in ids, "Deprecated pattern reached the corpus"
    assert "CAPEC-586" in ids


def test_capec_does_not_use_attack_style_fields(capec_file):
    """The reason copying the ATT&CK loader fails: the fields aren't there."""
    d = capec_mod.describe(capec_file)
    assert d["attack_style_check_catches"] == 0
    assert d["capec_style_check_catches"] > 0


def test_capec_keeps_draft(capec_file):
    ids = {e.payload["capec_id"] for e in loaders.load_capec(capec_file)}
    assert "CAPEC-777" in ids, "Draft means published-and-usable in CAPEC"


def test_capec_carries_cross_links(capec_file):
    e = next(e for e in loaders.load_capec(capec_file)
             if e.id == "capec-capec-586")
    assert e.payload["cwe_id"] == "CWE-502"
    assert e.payload["technique_id"] == "T1059"


def test_capec_mitigations_from_course_of_action(capec_file):
    mits = [e for e in loaders.load_capec(capec_file)
            if e.payload["content_type"] == "mitigation"]
    assert mits, "mitigations live in course-of-action objects, not a field"
    assert "serialization format" in mits[0].text


# ---------------------------------------------------------------- bug 2
def test_nvd_prefers_primary_cvss(nvd_dir):
    e = next(e for e in loaders.load_nvd(nvd_dir) if e.payload["cve_id"] == "CVE-2023-49076")
    assert e.payload["cvss"] == 6.5, "took metrics[0] instead of the Primary score"
    assert e.payload["cvss_source"] == "nvd@nist.gov"


def test_pick_metric_ignores_list_order():
    m = {"cvssMetricV31": [
        {"source": "x", "type": "Secondary", "cvssData": {"baseScore": 1.0}},
        {"source": "nvd@nist.gov", "type": "Primary", "cvssData": {"baseScore": 9.9}}]}
    _, chosen = loaders.pick_metric(m)
    assert chosen["cvssData"]["baseScore"] == 9.9


def test_nvd_drops_rejected(nvd_dir):
    ids = {e.payload["cve_id"] for e in loaders.load_nvd(nvd_dir)}
    assert "CVE-2023-00002" not in ids


def test_nvd_keeps_unscored_records(nvd_dir):
    e = next(e for e in loaders.load_nvd(nvd_dir) if e.payload["cve_id"] == "CVE-2024-00003")
    assert e.payload["severity"] == "UNKNOWN", "unscored records must survive"


def test_nvd_extracts_package_not_full_cpe(nvd_dir):
    e = next(e for e in loaders.load_nvd(nvd_dir) if e.payload["cve_id"] == "CVE-2023-49076")
    assert e.payload["package"] == ["newtonsoft:json.net"]


def test_nvd_scope_force_include_beats_filter(nvd_dir):
    sc = loaders.Scope(force_include=["CVE-2024-00003"], min_cvss=9.0, min_year=2030)
    ids = {e.payload["cve_id"] for e in loaders.load_nvd(nvd_dir, sc)}
    assert ids == {"CVE-2024-00003"}, "force-include must survive any filter"


# ---------------------------------------------------------------- bug 3
def test_tactic_order_read_from_file_not_hardcoded(attack_file):
    order = loaders.tactic_order(open(attack_file) and __import__("json").load(
        open(attack_file))["objects"])
    assert len(order) == 15
    assert "stealth" in order and "defense-impairment" in order


def test_technique_in_new_tactic_still_gets_a_rank(attack_file):
    e = next(e for e in loaders.load_attack(attack_file)
             if e.payload.get("technique_id") == "T9999")
    assert e.payload["tactic_rank"] == 7, "a hardcoded 14-tactic list loses this hop"


def test_attack_drops_revoked_and_deprecated(attack_file):
    ids = {e.payload.get("technique_id") for e in loaders.load_attack(attack_file)}
    assert "T0001" not in ids and "T0002" not in ids


def test_attack_mitigations_routed_separately(attack_file):
    mits = [e for e in loaders.load_attack(attack_file)
            if e.payload["content_type"] == "mitigation"]
    assert mits and mits[0].payload["mitigation_id"] == "M1026"
    assert mits[0].payload["technique_ids"] == ["T1078"]


# ---------------------------------------------------------------- CWE
def test_cwe_emits_two_chunks(cwe_file):
    e = list(loaders.load_cwe(cwe_file))
    kinds = {x.payload["content_type"] for x in e}
    assert kinds == {"description", "mitigation"}


def test_cwe_bridges_to_capec(cwe_file):
    e = next(x for x in loaders.load_cwe(cwe_file) if x.id == "cwe-502")
    assert e.payload["capec_ids"] == ["CAPEC-586"], "the CWE->CAPEC bridge"


def test_cwe_drops_deprecated(cwe_file):
    assert not any(x.payload["cwe_id"] == "CWE-999" for x in loaders.load_cwe(cwe_file))


def test_cwe_strips_xhtml(cwe_file):
    e = next(x for x in loaders.load_cwe(cwe_file) if x.id == "cwe-502")
    assert "<" not in e.text and "xhtml" not in e.text


# ---------------------------------------------------------------- OWASP
def test_owasp_parses_mapped_cwes(owasp_dir):
    e = next(iter(loaders.load_owasp(owasp_dir, ["2021"])))
    assert e.payload["cwe_ids"] == ["CWE-22", "CWE-284", "CWE-285"]


def test_owasp_ignores_front_matter(owasp_dir):
    assert len(list(loaders.load_owasp(owasp_dir, ["2021"]))) == 1


def test_owasp_keeps_headings_for_the_chunker(owasp_dir):
    e = next(iter(loaders.load_owasp(owasp_dir, ["2021"])))
    assert "## How to Prevent" in e.text, "clean-before-chunk would destroy this"


# ---------------------------------------------------------------- contract
def test_loaders_never_set_routing(capec_file, cwe_file, attack_file, owasp_dir):
    for it in (loaders.load_capec(capec_file), loaders.load_cwe(cwe_file),
               loaders.load_attack(attack_file), loaders.load_owasp(owasp_dir)):
        for e in it:
            e.validate(from_loader=True)


def test_validate_rejects_routing_from_a_loader():
    from sentinelai_knowledge.models import RawEntry
    e = RawEntry("x-1", "text", {"source": "CWE", "natural_id": "CWE-1",
                                 "content_type": "description", "routing": "both"})
    with pytest.raises(EntryError):
        e.validate(from_loader=True)


def test_ids_are_lowercase(cwe_file):
    for e in loaders.load_cwe(cwe_file):
        assert e.id == e.id.lower()
