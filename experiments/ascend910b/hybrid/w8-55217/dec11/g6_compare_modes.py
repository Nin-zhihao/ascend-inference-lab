"""Run three frozen vLLM reference cells and keep server-side activity evidence."""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import re
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from w8_service_cell import MANIFEST, percentile, population, send, steady

URL = "http://127.0.0.1:18082"
RUNNING = "vllm:num_requests_running"
COUNTERS = {
    key: "vllm:spec_decode_num_" + key + "_total"
    for key in ("drafts", "draft_tokens", "accepted_tokens")
}


def metrics():
    with urllib.request.urlopen(URL + "/metrics", timeout=5) as response:
        return response.read().decode()


def metric(raw, name):
    """Single engine and model. Keep a missing series distinct from zero."""
    values = []
    for line in raw.splitlines():
        if not line.startswith(name):
            continue
        match = re.fullmatch(re.escape(name) + r'(?:\{([^}]*)\})?\s+(\S+)(?:\s+\d+)?', line)
        if match:
            labels = match[1] or ""
            if 'model_name=' in labels and 'model_name="/model"' not in labels:
                continue
            values.append(float(match[2]))
    return sum(values) if values else None


def sample(stop, path):
    with path.open("x") as stream:
        while not stop.is_set():
            record = {"start": time.monotonic()}
            try:
                record["running"] = metric(metrics(), RUNNING)
            except (OSError, ValueError) as exc:
                record["error"] = repr(exc)
            record["end"] = time.monotonic()
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            stop.wait(0.5)


def graph_dispatch(out, start, end):
    cid = (out / "container.txt").read_text().strip()
    if not re.fullmatch(r"[a-f0-9]{64}", cid):
        raise ValueError("invalid experiment container id")
    log = subprocess.check_output(
        ["sudo", "-n", "docker", "logs", "--since", start, "--until", end, cid],
        stderr=subprocess.STDOUT,
    ).decode(errors="replace")
    clean = re.sub(r"\x1b\[[;\d]*m", "", log)
    buckets = []
    # Each table aggregates since the preceding stats flush. Skip the first
    # table since its interval may start before this workload.
    for window in clean.split("**CUDAGraph Stats:**")[2:]:
        for match in re.finditer(r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\w.]+)\s*\|\s*(\d+)\s*\|", window):
            raw, padded, extra, dispatch, count = match.groups()
            buckets.append(dict(raw=int(raw), padded=int(padded), extra=int(extra),
                                dispatch=dispatch, count=int(count)))
    return log, buckets


def run_cell(dataset, out, spec, c, mode):
    path = out / f"c{c}"
    path.mkdir()
    cell, inputs, seal = population(dataset, spec, "mixed-domain", 1024, c, 128)
    (path / "inputs.json").write_text(json.dumps(seal))
    before = metrics()
    (path / "before.prom").write_text(before)
    stop = threading.Event()
    sampler = threading.Thread(target=sample, args=(stop, path / "samples.jsonl"))
    sampler.start()
    rows = []
    utc_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        with concurrent.futures.ThreadPoolExecutor(c) as pool, (path / "requests.jsonl").open("x") as stream:
            for row in pool.map(send, ((i, x, 128) for i, x in enumerate(inputs))):
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    finally:
        stop.set()
        sampler.join()
    utc_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
    after = metrics()
    (path / "after.prom").write_text(after)
    assert len(rows) == cell["requests"] and all(r["ok"] for r in rows), [r.get("error") for r in rows if not r["ok"]][:3]
    start, end = min(r["start"] for r in rows), max(r["end"] for r in rows)
    samples = [json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()]
    counts = [s["running"] for s in samples if s.get("running") is not None and start <= s["start"] <= s["end"] <= end]
    deltas = {}
    for key, name in COUNTERS.items():
        first, last = metric(before, name), metric(after, name)
        deltas[key] = None if first is None or last is None else last - first
    active = all(v is not None for v in deltas.values()) and (
        deltas["drafts"] > 0 and 0 <= deltas["accepted_tokens"] <= deltas["draft_tokens"] <= 2 * deltas["drafts"]
        and deltas["draft_tokens"] > 0
    )
    verified = active if mode == "graph-mtp" else all(v in (None, 0) for v in deltas.values())
    log, buckets = graph_dispatch(out, utc_start, utc_end)
    (path / "server-window.log").write_text(log)
    full_target = any(row["dispatch"].split(".")[-1] == "FULL" and row["raw"] == (3*c if mode == "graph-mtp" else c)
                      and row["padded"] == (3*c if mode == "graph-mtp" else c) and row["count"] > 0 for row in buckets)
    result = dict(concurrency=c, requests=len(rows), seconds=end-start,
                  committed_tok_s=sum(r["received"] for r in rows)/(end-start),
                  p95={k: percentile([r[k] for r in rows], .95) for k in ("ttft", "tpot_ms", "e2e")},
                  steady_decode=steady(rows), running_samples=len(counts), peak_running=max(counts, default=None),
                  speculative_counter_delta=deltas, draft_mode_verified=verified, mode=mode,
                  target_dispatch_buckets=buckets, full_target_dispatch_seen=full_target,
                  scope="quick reference, runtime dispatch independent of kernel replay profiling")
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    return result["peak_running"] == c and verified and (mode == "eager" or full_target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("eager", "graph-only", "graph-mtp"))
    args = parser.parse_args()
    raw = (args.dataset / "manifest.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == MANIFEST
    with urllib.request.urlopen(URL + "/v1/models", timeout=5) as response:
        assert any(m["id"] == "/model" for m in json.load(response)["data"])
    verified = [run_cell(args.dataset, args.out, json.loads(raw), c, args.mode) for c in (4, 8, 16)]
    if not all(verified):
        raise ValueError(f"server concurrency, speculative counters or target graph shape unverified: {verified}")


if __name__ == "__main__":
    main()
