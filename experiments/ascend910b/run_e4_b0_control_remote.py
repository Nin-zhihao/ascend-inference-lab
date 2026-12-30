"""Run an original eager control with exactly the E4 short diagnostic inputs."""
import json
import pathlib
import subprocess
import time
import urllib.request

ROOT = pathlib.Path("/home/armuser/strata-910b-poc-20261116")
BASE = ROOT / "evidence"
CONTAINER = "strata-910b-e0-20261116"
PHASE = "e3-b0-original-16"


def run(*args):
    subprocess.run(args, check=True)


run("sudo", "-n", "docker", "stop", "-t", "30", CONTAINER)
run("sudo", "-n", "docker", "start", CONTAINER)
run("python3", str(ROOT / "launch_candidate_remote.py"), "16", "b0-original")
for _ in range(150):
    try:
        with urllib.request.urlopen("http://127.0.0.1:18081/health", timeout=4) as response:
            if response.status == 200:
                break
    except OSError:
        time.sleep(3)
else:
    raise RuntimeError("original eager control did not become healthy")
launch = json.loads((BASE / (PHASE + "-launch.json")).read_bytes())
assert launch["source_modified"] is False
assert "--enforce-eager" in launch["command"] and "--profiler-config" not in launch["command"]
corpus = json.loads((BASE / "e4-screen-inputs/manifest.json").read_bytes())
for domain in ("same-domain", "mixed-domain"):
    for repetition in ("cold", "hot"):
        label = PHASE + "-" + domain + "-" + repetition + "-diagnostic"
        freeze = BASE / (label + "-freeze.json")
        with freeze.open("x") as stream:
            json.dump({"input_tokens": 1024, "input_sha256": corpus["files"][domain]["sha256"],
                       "engine_launch": launch, "phase": "E4 diagnostic original control, not E5",
                       "cache_state": "no expert offload; first pass" if repetition == "cold" else "no expert offload; repeated input"}, stream)
        run("sudo", "-n", "docker", "exec", CONTAINER, "python3", "/experiment/benchmark.py",
            "--inputs", "/experiment/evidence/e4-screen-inputs/" + domain + ".json",
            "--freeze", "/experiment/evidence/" + freeze.name, "--output", "/experiment/evidence/" + label,
            "--concurrency", "8", "--requests", "8", "--output-tokens", "32")
run("python3", str(ROOT / "collect_kv_remote.py"), "describe_routed_offload", PHASE + "-stats.json")
run("python3", str(ROOT / "collect_kv_remote.py"), "describe_frozen_kv", PHASE + "-kv.json")
print(json.dumps({"phase": PHASE, "completed": True}))
