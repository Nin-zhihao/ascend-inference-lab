"""Validate paired short C8 runs and extract per-cell counter deltas."""
import argparse
import json
from pathlib import Path


PHASES = {"original": "e3-b0-original-201", "old_prefetch": "e3-candidate-202",
          "no_prediction": "e3-candidate-203"}


def read(path):
    return json.loads(path.read_bytes())


def normalized(launch):
    command = launch["command"][:]
    assert "--enforce-eager" in command and "--profiler-config" not in command
    offset = command.index("--additional-config") + 1
    extra = json.loads(command[offset])
    extra.pop("routed_expert_offload", None)
    command[offset] = extra
    return command, launch["env"]


def audit(root):
    launches = {key: read(root / f"{phase}-launch.json") for key, phase in PHASES.items()}
    assert not launches["original"]["source_modified"]
    assert normalized(launches["original"]) == normalized(launches["old_prefetch"]) == normalized(launches["no_prediction"])
    cells = []
    for domain in ("same-domain", "mixed-domain"):
        for cache in ("cold", "hot"):
            cell = {"domain": domain, "cache": cache}
            identity = []
            for key, phase in PHASES.items():
                label = f"{phase}-{domain}-{cache}-diagnostic"
                run = root / label
                manifest = read(run / "manifest.json")
                args = manifest["arguments"]
                assert (args["concurrency"], args["requests"], args["output_tokens"]) == (8, 8, 32)
                identity.append((manifest["input_sha256"], manifest["script_sha256"]))
                summary = read(run / "summary.json")
                assert summary["passed"] and summary["valid"] == 8
                rows = [json.loads(line) for line in (run / "requests.jsonl").read_bytes().splitlines()]
                assert sorted(row["sequence"] for row in rows) == list(range(8))
                assert all(row["http_status"] == 200 and row["sse_done"] and row["error"] is None
                           and row["usage"]["prompt_tokens"] == 1024
                           and row["usage"]["completion_tokens"] == 32 for row in rows)
                cell[key] = {"output_tokens_s": summary["output_tokens_s"],
                             **{f"p95_{m}": d["p95"] for m, d in summary["metrics"].items()}}
                if key != "original":
                    before = read(root / f"{label}-before.json")["results"][0]["runtimes"][0]
                    after = read(root / f"{label}-stats.json")["results"][0]["runtimes"][0]
                    for field in ("stats", "prefetch"):
                        old, new = before.get(field) or {}, after.get(field) or {}
                        deltas = {name: value - old.get(name, 0) for name, value in new.items()
                                  if type(value) is int}
                        assert all(value >= 0 for value in deltas.values())
                        cell[key][field] = deltas
            assert identity[0] == identity[1] == identity[2]
            cells.append(cell)
    return {"formal_acceptance": False, "cells": cells}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2))
