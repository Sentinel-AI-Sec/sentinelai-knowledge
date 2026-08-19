"""python -m sentinelai_knowledge.cli <probe|describe|ingest|validate>"""
from __future__ import annotations
import argparse, json, os, sys
from . import config, pipeline, preprocess, manifest as mf


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sentinelai_knowledge")
    ap.add_argument("command", choices=["probe", "describe", "ingest", "validate"])
    ap.add_argument("--config"); ap.add_argument("--data"); ap.add_argument("--nvd")
    ap.add_argument("--out"); ap.add_argument("--nvd-limit", type=int)
    a = ap.parse_args(argv)

    cfg = config.load(a.config)
    data = a.data or cfg["paths"]["data"]
    nvd = a.nvd or cfg["paths"]["nvd"]
    out = a.out or cfg["paths"]["out"]
    eds = cfg["sources"]["owasp"]["editions"]

    if a.command == "describe":
        from .loaders import attack, capec, cwe, owasp
        rep = {}
        for name, fn, p in (("ATTACK", attack.describe, f"{data}/enterprise-attack.json"),
                            ("CAPEC", capec.describe, f"{data}/stix-capec.json"),
                            ("CWE", cwe.describe, f"{data}/cwec_latest.xml"),
                            ("OWASP", owasp.describe, f"{data}/Top10")):
            if os.path.exists(p):
                rep[name] = fn(p)
        print(json.dumps(rep, indent=2)); return 0

    if a.command == "probe":
        pipeline.probe(data, nvd, config.scope_from(cfg), nvd_limit=a.nvd_limit or 200)
        return 0

    if a.command == "ingest":
        scope = config.scope_from(cfg)
        entries, counts, paths = pipeline.load_all(data, nvd, scope, eds,
                                                   nvd_limit=a.nvd_limit)
        version = mf.new_version()
        chunks, stats = preprocess.run(entries, version)
        m = mf.build(version, chunks, paths, cfg["embedding"],
                     cfg["sources"]["nvd"]["scope"], {**stats, **scope.stats})
        mf.write(m, os.path.join(out, "corpus_manifest.json"))
        print(json.dumps(m["chunks"], indent=2)); return 0

    print("validate: run from the notebook - it needs a live Qdrant client")
    return 0


if __name__ == "__main__":
    sys.exit(main())
