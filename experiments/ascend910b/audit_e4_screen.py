"""Independently summarize compact E4 cold/hot evidence and phase counters."""
import argparse
import json
import pathlib
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def counter_delta(before, after):
    def runtime(record):
        runtimes = record["results"][0]["runtimes"]
        assert len(runtimes) == 1
        return runtimes[0]

    a, b = runtime(before), runtime(after)
    assert a["layers"] == b["layers"] == 40
    assert a["fallback_bytes"] == b["fallback_bytes"] == 809500672
    d = {key: value - a["stats"].get(key, 0)
         for key, value in b["stats"].items()}
    assert min(d.values()) >= 0
    assert d["expert_demand"] == d["hits"] + d["misses"]
    assert d["h2d_bytes"] == d["fallback_h2d_bytes"] + d["slot_h2d_bytes"]
    assert d["fallback_h2d_bytes"] <= d["fallback_forwards"] * b["fallback_bytes"]
    p = {key: b["prefetch"][key] - a["prefetch"][key] for key in ("scheduled", "useful", "wasted", "bytes")}
    assert min(p.values()) >= 0
    assert p["scheduled"] - p["useful"] - p["wasted"] == int(b["prefetch"]["pending"]) - int(a["prefetch"]["pending"])
    assert p["scheduled"] * (b["fallback_bytes"] // 256) == p["bytes"]
    return {"counters": d, "prefetch": p,
            "prefetch_waste_share": p["wasted"] / (p["useful"] + p["wasted"]) if p["useful"] + p["wasted"] else None,
            "slot_hit_share": d["hits"] / d["expert_demand"] if d["expert_demand"] else None,
            "fallback_share": d["fallback_forwards"] / (d["fallback_forwards"] + d["slot_forwards"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("mode", choices=("diagnostic", "formal"))
    args = parser.parse_args()
    start = 9 if args.mode == "diagnostic" else 12
    suffix = "-diagnostic" if args.mode == "diagnostic" else ""
    rows = []
    for idx, slots in enumerate((64, 128, 192), start):
        phase = f"e3-candidate-{idx}"
        launch = read(args.evidence / (phase + "-launch.json"))
        cmd = launch["command"]
        spec = json.loads(cmd[cmd.index("--additional-config") + 1])["routed_expert_offload"]
        assert spec["slots"] == slots and spec["policy"] == "prefetch"
        assert "--profiler-config" not in cmd
        for domain in ("same-domain", "mixed-domain"):
            for temperature in ("cold", "hot"):
                label = phase + "-" + domain + "-" + temperature + suffix
                base = args.evidence / label
                manifest = read(base / "manifest.json")
                opts = manifest["arguments"]
                assert opts["concurrency"] == 8
                n, tokens = (8, 32) if args.mode == "diagnostic" else (40, 1024)
                assert opts["requests"] == n and opts["output_tokens"] == tokens
                recorded = read(base / "summary.json")
                checked = json.loads(subprocess.check_output([
                    sys.executable, str(pathlib.Path(__file__).with_name("audit_run.py")),
                    str(base), "--inputs", str(base / "inputs.json"),
                ]))
                assert checked["passed"] and checked["valid"] == n
                assert checked["rows"] == n and recorded["valid"] == n
                measured = counter_delta(read(args.evidence / (label + "-before.json")),
                                         read(args.evidence / (label + "-stats.json")))
                rows.append({"label": label, "slots": slots, "domain": domain, "cache_state": temperature,
                             "load": recorded, "audit": checked, **measured})
    assert len(rows) == 12
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({"mode": args.mode, "not_formal_acceptance": True, "cells": rows}, stream, indent=2)


if __name__ == "__main__":
    main()
