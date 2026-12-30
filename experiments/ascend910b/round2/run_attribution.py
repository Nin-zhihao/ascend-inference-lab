"""Replay grouped prompts through the frozen stock/candidate containers with an isolated observer."""

import hashlib
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from validate_target import IMAGE, D, P, R, cmd, mounts


def api(path, data=None):
    request = Request(
        "http://127.0.0.1:18081/" + path,
        data=None if data is None else json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=450) as response:
        return response.read()


def rpc(method, **kwargs):
    return json.loads(api("collective_rpc", {"method": method, "kwargs": kwargs}))[
        "results"
    ][0]


def run(stage, out, controlled=False, d2d=False, profile=False):
    candidate = stage == "candidate"
    cfg = json.loads(
        (
            R
            / "runs/validation-20261204"
            / ("candidate-eager" if candidate else "stock-eager")
            / "launch.json"
        ).read_bytes()
    )
    name = "strata-" + out.parent.name + "-" + stage
    args = cfg["command"].copy()
    args[args.index("--worker-extension-cls") + 1] = (
        "attribution_observer.AttributionObserver"
    )
    env = dict(cfg["env"])
    env["PYTHONPATH"] = "/migration:" + env["PYTHONPATH"]
    params = mounts(name)
    for k, v in env.items():
        params += ["-e", f"{k}={v}"]
    cmd(*params, IMAGE, "-lc", "exec " + shlex.join(args))
    try:
        if candidate:
            src = P / "round2/routing-242-src"
            dst = name + ":/vllm-workspace/vllm-ascend/vllm_ascend/"
            for f, h in cfg["overlay_sha256"].items():
                assert hashlib.sha256((src / f).read_bytes()).hexdigest() == h
            for f, target in [
                ("expert_offload", ""),
                ("ascend_config.py", "ascend_config.py"),
                ("modelslim_config.py", "quantization/configs/modelslim_config.py"),
            ]:
                cmd(*D, "cp", src / f, dst + target)
        cmd(*D, "start", name)
        for _ in range(240):
            try:
                api("health")
                break
            except OSError:
                if (
                    subprocess.check_output(
                        [*D, "inspect", "-f", "{{.State.Running}}", name]
                    ).strip()
                    != b"true"
                ):
                    raise
                time.sleep(3)
        else:
            raise TimeoutError("readiness")
        prompts = json.loads((R / "frozen-mixed-domain-1024.json").read_bytes())
        cases = [("warmup", 4, None), ("c4-a", 4, "parity"), ("c4-b", 4, "parity")] + (
            [("c8-control", 8, None), ("c8", 8, "traffic")] if candidate else []
        )
        if controlled:
            cases = [("warmup", 4, None), ("c4-a", 4, "state"), ("c4-b", 4, "state")]
        if d2d:
            assert candidate
            cases = [
                ("warmup", 8, None),
                ("traffic", 8, "traffic"),
                ("verify-d2d", 8, None),
            ]
            cases += [(label, 8, "schedule") for label in ("a1", "b1", "b2", "a2")]
        if profile:
            cases = [("warmup", 8, None), ("p-a", 8, "traffic"), ("p-b", 8, "traffic")]
        for label, n, mode in cases:
            if profile and mode:
                rpc("allocator_sample", reset=True)
            if d2d:
                previous = rpc(
                    "configure_d2d",
                    enabled=label in ("verify-d2d", "b1", "b2", "p-b"),
                    verify=label == "verify-d2d",
                )
                (out / (label + "-previous-variant.json")).write_text(
                    json.dumps(previous)
                )
            if mode:
                assert rpc("begin_attribution", mode=mode)["layers"] == 40
            start = time.perf_counter()
            payload = {
                "model": "strata-baseline-35b",
                "prompt": prompts[:n],
                "max_tokens": 32,
                "temperature": 0,
                "seed": 42,
                "ignore_eos": True,
                "return_token_ids": True,
            }
            if (controlled and mode) or d2d:
                api("pause?mode=keep&clear_cache=false", {})
                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(api, "v1/completions", payload)
                    try:
                        time.sleep(1.5)
                    finally:
                        start = time.perf_counter()
                        api("resume", {})
                    response = json.loads(future.result())
            else:
                response = json.loads(api("v1/completions", payload))
            elapsed = time.perf_counter() - start
            (out / (label + ".json")).write_text(
                json.dumps({"response": response, "wall_s": elapsed})
            )
            if profile and mode:
                (out / (label + "-allocation.json")).write_text(
                    json.dumps(rpc("allocator_sample"))
                )
            if mode:
                (out / (label + "-trace.json")).write_text(
                    json.dumps(rpc("end_attribution")["steps"])
                )
            assert (
                len(response["choices"]) == n
                and response["usage"]["completion_tokens"] == 32 * n
            )
            print(stage, label, elapsed, flush=True)
            if d2d and label == "verify-d2d":
                (out / "failure-recovery.json").write_text(
                    json.dumps(rpc("test_d2d_invalidation"))
                )
    finally:
        cmd(
            *D,
            "logs",
            name,
            stdout=(out / "engine.log").open("wb"),
            stderr=subprocess.STDOUT,
        )
        cmd(*D, "stop", "-t", "25", name)


if __name__ == "__main__":
    directory = R / "runs" / sys.argv[1]
    directory.mkdir(exist_ok=True)
    controlled = "--controlled" in sys.argv[2:]
    for stage in (arg for arg in sys.argv[2:] if not arg.startswith("--")):
        out = directory / stage
        out.mkdir()
        run(
            stage,
            out,
            controlled,
            "--d2d" in sys.argv[2:] or "--profile" in sys.argv[2:],
            "--profile" in sys.argv[2:],
        )
