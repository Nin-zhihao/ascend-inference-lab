"""Summarize validated AISBench formal runs while preserving native artifacts."""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import sqlite3

import numpy as np


def metric_samples(path):
    result = {}
    for line in path.read_text().splitlines():
        if line.startswith("vllm:"):
            label, value, *_ = line.split()
            result[label] = float(value)
    return result


def read_timestamps(detail_path, detail):
    database = detail_path.parent / "db_data" / detail["db_name"]
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as conn:
        blob, = conn.execute(
            "SELECT arr_blob FROM numpy_store WHERE id = ?",
            (detail["time_points"]["__db_ref__"],),
        ).fetchone()
    return np.load(io.BytesIO(blob), allow_pickle=False)


def summarize(run):
    evidence = json.loads((run / "validation.json").read_text())
    if evidence["invalid"] or evidence["expected"] != evidence["observed"] or not evidence["summaries"]:
        return None
    summary_path = run / evidence["summaries"][0]
    native = json.loads(summary_path.with_suffix(".json").read_text())
    detail_path = summary_path.with_name(summary_path.stem + "_details.jsonl")
    mode, length, concurrency, repeat = run.parts[-4:]
    result = dict(mode=mode, input_tokens=int(length), output_tokens=1024, concurrency=int(concurrency[1:]), repeat=repeat, success=evidence["observed"], failed=native["Failed Requests"]["total"])
    fields = {"duration_ms":"Benchmark Duration", "requests_per_s":"Request Throughput", "input_tok_s":"Input Token Throughput", "output_tok_s":"Output Token Throughput", "total_tok_s":"Total Token Throughput"}
    for key, label in fields.items():
        result[key] = float(native[label]["total"].split()[0])
    latencies = {name: [] for name in ("ttft", "tpot", "itl", "e2e")}
    for line in detail_path.read_text().splitlines():
        detail = json.loads(line)
        timestamps = read_timestamps(detail_path, detail)
        first = timestamps[1] - timestamps[0]
        e2e = timestamps[-1] - timestamps[0]
        latencies["ttft"].append(first)
        latencies["tpot"].append((e2e - first) / (detail["output_tokens"] - 1))
        latencies["e2e"].append(e2e)
        latencies["itl"].extend(np.diff(timestamps[1:]))
    for name, values in latencies.items():
        for stat, value in zip(("mean","p50","p95","p99"), (np.mean(values), *np.percentile(values, [50,95,99]))):
            result[f"{name}_{stat}_ms"] = round(float(value) * 1000, 4)
    before = metric_samples(run / "metrics-before.txt")
    after = metric_samples(run / "metrics-after.txt")
    for key, prefix in {"drafts":"spec_decode_num_drafts_total", "draft_tokens":"spec_decode_num_draft_tokens_total", "accepted":"spec_decode_num_accepted_tokens_total", "preemptions":"num_preemptions_total"}.items():
        result[key] = sum(value - before.get(label, 0) for label, value in after.items() if label.startswith(f"vllm:{prefix}{{"))
    if result["drafts"]:
        result["accepted_per_draft"] = result["accepted"] / result["drafts"]
        result["acceptance_rate"] = result["accepted"] / result["draft_tokens"]
        for label, value in after.items():
            if label.startswith("vllm:spec_decode_num_accepted_tokens_per_pos_total{"):
                position = re.search(r'position="(\d+)"', label)[1]
                result[f"acceptance_position_{position}"] = (value - before.get(label, 0)) / result["drafts"]
    resource_text = (run / "resources.txt").read_text()
    hbm = re.findall(r"\|\s*\d+\s*\|\s*\S+\s*\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*65536", resource_text)
    result["hbm_peak_mib"] = max(map(int, hbm), default=None)
    gauges = {'kv_peak_fraction': 'kv_cache_usage_perc', 'running_peak': 'num_requests_running', 'waiting_peak': 'num_requests_waiting'}
    for key, name in gauges.items():
        samples = re.findall(rf'^vllm:{name}\{{[^}}]*\}} (\S+)', resource_text, flags=re.MULTILINE)
        result[key] = max(map(float, samples), default=None)
    mem = re.findall(r'^Mem:\s+\d+\s+(\d+)', resource_text, flags=re.MULTILINE)
    result['host_used_peak_mib'] = max(map(int, mem), default=None)
    cpu = [list(map(int, sample.split()))[:8] for sample in re.findall(r'^cpu\s+([0-9 ]+)$', resource_text, flags=re.MULTILINE)]
    cpu_busy = []
    for left, right in zip(cpu, cpu[1:]):
        delta = [y - x for x, y in zip(left, right)]
        if sum(delta) > 0:
            cpu_busy.append(1 - sum(delta[3:5]) / sum(delta))
    result['host_cpu_peak_fraction'] = max(cpu_busy, default=None)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = (validation.parent for validation in sorted(args.root.resolve().rglob("validation.json")))
    rows = [row for run in runs if re.fullmatch(r"r\d+", run.name) and (row := summarize(run))]
    if not rows:
        raise SystemExit("No validated formal runs")
    fields = dict.fromkeys(field for row in rows for field in row)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} validated rounds to {args.output}")


if __name__ == "__main__":
    main()
