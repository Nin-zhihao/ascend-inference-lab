"""Audit original controls and report diagnostic ratios without claiming G3."""
import json
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parent
evidence = root / "evidence"
candidate = json.loads((evidence / "e4-diagnostic-audit.json").read_bytes())
phase = "e3-b0-original-16"
baseline_launch = json.loads((evidence / (phase + "-launch.json")).read_bytes())
stats = json.loads((evidence / (phase + "-stats.json")).read_bytes())["results"][0]
assert stats["runtimes"] == []


def normalized(command):
    value = list(command)
    pos = value.index("--additional-config") + 1
    config = json.loads(value[pos])
    config.pop("routed_expert_offload", None)
    value[pos] = config
    return value


assert not baseline_launch["source_modified"]
results = []
for cell in candidate["cells"]:
    label = phase + "-" + cell["domain"] + "-" + cell["cache_state"] + "-diagnostic"
    base = evidence / label
    audit = json.loads(subprocess.check_output([
        sys.executable, str(root / "audit_run.py"), str(base), "--inputs", str(base / "inputs.json"),
    ]))
    original = json.loads((base / "summary.json").read_bytes())
    cbase = evidence / cell["label"]
    m0 = json.loads((base / "manifest.json").read_bytes())
    m1 = json.loads((cbase / "manifest.json").read_bytes())
    cphase = cell["label"].split("-same-domain")[0].split("-mixed-domain")[0]
    claunch = json.loads((evidence / (cphase + "-launch.json")).read_bytes())
    assert normalized(baseline_launch["command"]) == normalized(claunch["command"])
    assert baseline_launch["env"] == claunch["env"]
    assert m0["input_sha256"] == m1["input_sha256"] and m0["script_sha256"] == m1["script_sha256"]
    assert original["passed"] and audit["valid"] == 8
    results.append({"slots": cell["slots"], "domain": cell["domain"], "cache_state": cell["cache_state"],
                    "candidate": cell["load"], "b0": original,
                    "output_throughput_ratio": cell["load"]["output_tokens_s"] / original["output_tokens_s"],
                    "p95_ratios": {metric: cell["load"]["metrics"][metric]["p95"] / original["metrics"][metric]["p95"]
                                   for metric in ("ttft_s", "tpot_ms", "e2e_s")}})
out = evidence / "e4-diagnostic-control-audit.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump({"not_G3_or_G4": True, "protocol": "C8; 8 requests; 1024 input; 32 output; fixed KV; one round",
               "controls": "same image, command, environment, input SHA and benchmark SHA; original has no offload runtime",
               "cells": results}, stream, indent=2)
print(json.dumps({"cells": len(results), "audit": str(out)}))
