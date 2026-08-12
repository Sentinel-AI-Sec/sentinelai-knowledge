"""Synthetic fixtures. Tests must run in CI without 2 GB of downloads."""
import json, os, pytest


@pytest.fixture
def capec_file(tmp_path):
    """A live pattern, a Deprecated one, a Draft one, and a course-of-action.
    CRITICALLY: none of them has `revoked` or `x_mitre_deprecated`."""
    bundle = {"objects": [
        {"type": "attack-pattern", "id": "attack-pattern--live",
         "name": "Object Injection",
         "description": "An adversary injects malicious serialized content.",
         "x_capec_status": "Stable", "x_capec_abstraction": "Standard",
         "x_capec_typical_severity": "High",
         "x_capec_prerequisites": ["The application deserializes untrusted data."],
         "external_references": [
             {"source_name": "capec", "external_id": "586"},
             {"source_name": "cwe", "external_id": "CWE-502"},
             {"source_name": "ATTACK", "external_id": "T1059"}]},
        {"type": "attack-pattern", "id": "attack-pattern--dead",
         "name": "Old Thing", "description": "Thin.",
         "x_capec_status": "Deprecated",
         "external_references": [{"source_name": "capec", "external_id": "999"}]},
        {"type": "attack-pattern", "id": "attack-pattern--draft",
         "name": "Draft Thing",
         "description": "A published pattern still being refined.",
         "x_capec_status": "Draft",
         "external_references": [{"source_name": "capec", "external_id": "777"}]},
        {"type": "course-of-action", "id": "course-of-action--m1",
         "name": "Use a safe serializer",
         "description": "Use a serialization format that does not permit code execution."},
        {"type": "relationship", "relationship_type": "mitigates",
         "source_ref": "course-of-action--m1", "target_ref": "attack-pattern--live"},
    ]}
    p = tmp_path / "stix-capec.json"
    p.write_text(json.dumps(bundle))
    return str(p)


@pytest.fixture
def attack_file(tmp_path):
    """15 tactics including two that are NOT in the classic 14."""
    tactics = ["reconnaissance", "resource-development", "initial-access", "execution",
               "persistence", "privilege-escalation", "stealth", "defense-impairment",
               "credential-access", "discovery", "lateral-movement", "collection",
               "command-and-control", "exfiltration", "impact"]
    objs = [{"type": "x-mitre-tactic", "id": f"x-mitre-tactic--{t}",
             "x_mitre_shortname": t} for t in tactics]
    objs.append({"type": "x-mitre-matrix", "id": "x-mitre-matrix--enterprise",
                 "tactic_refs": [f"x-mitre-tactic--{t}" for t in tactics]})
    objs += [
        {"type": "attack-pattern", "id": "attack-pattern--t1078",
         "name": "Valid Accounts",
         "description": "Adversaries may obtain and abuse credentials of existing accounts.",
         "kill_chain_phases": [{"kill_chain_name": "mitre-attack",
                                "phase_name": "privilege-escalation"}],
         "external_references": [{"source_name": "mitre-attack", "external_id": "T1078"}],
         "x_mitre_platforms": ["IaaS", "SaaS"], "revoked": False,
         "x_mitre_deprecated": False},
        {"type": "attack-pattern", "id": "attack-pattern--stealthy",
         "name": "Stealth Technique", "description": "Lives in a new tactic.",
         "kill_chain_phases": [{"kill_chain_name": "mitre-attack",
                                "phase_name": "stealth"}],
         "external_references": [{"source_name": "mitre-attack", "external_id": "T9999"}]},
        {"type": "attack-pattern", "id": "attack-pattern--gone",
         "name": "Retired", "description": "Old.", "revoked": True,
         "external_references": [{"source_name": "mitre-attack", "external_id": "T0001"}]},
        {"type": "attack-pattern", "id": "attack-pattern--dep",
         "name": "Deprecated", "description": "Old.", "x_mitre_deprecated": True,
         "external_references": [{"source_name": "mitre-attack", "external_id": "T0002"}]},
        {"type": "course-of-action", "id": "course-of-action--m1026",
         "name": "Privileged Account Management",
         "description": "Manage the creation and permissions of privileged accounts.",
         "external_references": [{"source_name": "mitre-attack", "external_id": "M1026"}]},
        {"type": "relationship", "relationship_type": "mitigates",
         "source_ref": "course-of-action--m1026", "target_ref": "attack-pattern--t1078"},
    ]
    p = tmp_path / "enterprise-attack.json"
    p.write_text(json.dumps({"objects": objs}))
    return str(p)


@pytest.fixture
def nvd_dir(tmp_path):
    """CVE-A is scored by TWO organisations, Secondary listed FIRST.
    CVE-B is REJECTED. CVE-C has no score at all."""
    d = tmp_path / "nvd"; d.mkdir()
    data = {"cve_items": [
        {"id": "CVE-2023-49076", "published": "2023-11-28T00:00:00",
         "vulnStatus": "Analyzed",
         "descriptions": [{"lang": "en",
                           "value": "A deserialization flaw allows remote attackers "
                                    "to execute code. CVSS:3.1/AV:N/AC:L/PR:N "
                                    "See https://example.com/advisory for detail."},
                          {"lang": "es", "value": "no."}],
         "metrics": {"cvssMetricV31": [
             {"source": "security-advisories@github.com", "type": "Secondary",
              "cvssData": {"baseScore": 4.3, "baseSeverity": "MEDIUM"}},
             {"source": "nvd@nist.gov", "type": "Primary",
              "cvssData": {"baseScore": 6.5, "baseSeverity": "MEDIUM"}}]},
         "weaknesses": [{"description": [{"value": "CWE-502"}]}],
         "configurations": [{"nodes": [{"cpeMatch": [
             {"criteria": "cpe:2.3:a:newtonsoft:json.net:12.0.1:*:*:*:*:*:*:*"}]}]}]},
        {"id": "CVE-2023-00002", "published": "2023-01-01T00:00:00",
         "vulnStatus": "Rejected",
         "descriptions": [{"lang": "en", "value": "** REJECT ** do not use."}]},
        {"id": "CVE-2024-00003", "published": "2024-06-01T00:00:00",
         "vulnStatus": "Awaiting Analysis",
         "descriptions": [{"lang": "en",
                           "value": "An unscored issue permits privilege escalation "
                                    "through an unchecked path."}],
         "metrics": {}},
    ]}
    (d / "CVE-2023.json").write_text(json.dumps(data))
    return str(d)


@pytest.fixture
def cwe_file(tmp_path):
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7" Version="4.18">
 <Weaknesses>
  <Weakness ID="502" Name="Deserialization of Untrusted Data"
            Abstraction="Base" Status="Draft">
   <Description>The product deserializes untrusted data without sufficiently
     verifying that the resulting data will be <xhtml:i
     xmlns:xhtml="http://www.w3.org/1999/xhtml">valid</xhtml:i>.</Description>
   <Extended_Description>It is often convenient to serialize objects.</Extended_Description>
   <Related_Attack_Patterns>
     <Related_Attack_Pattern CAPEC_ID="586"/>
   </Related_Attack_Patterns>
   <Potential_Mitigations>
     <Mitigation>
       <Phase>Architecture and Design</Phase>
       <Description>Use the signing features of the language to assure that
         deserialized data has not been tainted.</Description>
     </Mitigation>
   </Potential_Mitigations>
  </Weakness>
  <Weakness ID="999" Name="Gone" Abstraction="Base" Status="Deprecated">
   <Description>This entry has been deprecated.</Description>
  </Weakness>
 </Weaknesses>
</Weakness_Catalog>"""
    p = tmp_path / "cwec_latest.xml"; p.write_text(xml)
    return str(p)


@pytest.fixture
def owasp_dir(tmp_path):
    d = tmp_path / "Top10" / "2021" / "docs" / "en"
    d.mkdir(parents=True)
    (d / "A01_2021-Broken_Access_Control.md").write_text(
        "# A01:2021 - Broken Access Control\n\n"
        "## Description\n\nAccess control enforces policy such that users cannot act "
        "outside of their intended permissions. " + ("Failures lead to disclosure. " * 20) +
        "\n\n## How to Prevent\n\nExcept for public resources, deny by default. " +
        ("Enforce record ownership. " * 20) +
        "\n\n## List of Mapped CWEs\n\nCWE-22, CWE-284, CWE-285\n")
    (d / "0x00_index.md").write_text("# front matter, must be ignored\n")
    return str(tmp_path / "Top10")
