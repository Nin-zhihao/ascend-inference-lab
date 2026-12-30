"""Single-run worker for the 910B4 SGLang smoke and frozen Graph C8 baseline."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

EXPECTED_CPUS = frozenset((*range(8), *range(12, 32)))
CPUSET = "0-7,12-31"
IMAGE = "quay.nju.edu.cn/ascend/sglang@sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5"
MODEL = "/home/labuser/workspace/strata-910b-migration-20261203/models/w8-canonical"
INPUT = "/home/labuser/workspace/strata-910b-migration-20261203/frozen-mixed-domain-1024.json"
ROOT = Path("/home/labuser/workspace/strata-w8-55217/rsi-smoke")
W8_CLIENT = ROOT.parent / "w8_service_cell.py"
W8_AUDIT = ROOT.parent / "audit_service_stream.py"
W8_INPUTS = Path(MODEL).parents[1] / "project/round2/formal-inputs-242"
W8_CLIENT_SHA = "9cf0f7100af3609fd0a9077396519765c77557a574bfff8b70a0bbdaeb3b9451"
W8_AUDIT_SHA = "a0ddb4617b57ac20234c897f271b8666822a1fd2016726993518e664fa94dfe1"
W8_DATA_SHA = "9c29c6eaf19e2bb92b9f248f5a9e1b1d8a07671c12174b75691d3d9f521dd2c5"
W8_INPUT_SHA = "e62e723e5773370ba8f52766ad7f874dc51999a83d31bff397e4206db701e940"
W8_POPULATION_SHA = "f3bd2bf66bf40382e22270cf824b93e07d39e92bf574e625b224a64dc2703cc7"
W8_CHECKPOINT_SHA = "1261bbe50d7314a5db8936c2eebb36ca13eae2e3250661ca6b9dd257e9d37ab1"
GRAPH_IMAGE = "sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802"
GRAPH_CELL = dict(input_tokens=8192, output_tokens=1024, concurrency=8, requests=40)
GRAPH_OUTPUT_POPULATION_SHA = "32badac45c5bda6cf0d8e04aab171907050768fca933a283df3920af32b8b31d"
PORT = 18082
STOP_TEMPERATURE_C = 100.0
STARTUP_TIMEOUT_S = 600
FINGERPRINT_FIELDS = ("architecture", "device_model", "driver", "firmware", "host_cann", "host_opp",
                      "container_cann", "container_opp", "image_digest", "source_revision")
DOCKER = ["sudo", "-n", "docker"]
# Measured on x86-lab and the pinned SGLang smoke container. Never learn from a candidate.
FROZEN_RUNTIME = {
    "architecture": "910B4", "device_model": "910B4-1", "driver": "26.0.rc1", "firmware": "7.7.0.10.220",
    "host_cann": "9.0.0", "host_opp": "9.0.0", "container_cann": "9.0.0", "container_opp": "9.0.0",
    "image_digest": "sha256:c2df37b3d5223d7e015b13e769d3271622cfd0516aa57fd96db1ec1de722a2b5",
    "source_revision": "sha256:2f785e0dd399f0b98eea9b6373b4f03a4744c0d6f7de8d2077f9de563fba5a07",
}
# Historical B0 container 810f27c7848e has the same source and toolkit, a different image ID.
GRAPH_RUNTIME = {**FROZEN_RUNTIME, "image_digest": GRAPH_IMAGE}


class StopRun(RuntimeError):
    pass


def validate_fingerprint(expected: dict, actual: dict) -> None:
    for record in (expected, actual):
        missing = [key for key in FINGERPRINT_FIELDS if not isinstance(record.get(key), str)
                   or record[key].strip().lower() in {"", "na", "n/a", "unknown", "none"}]
        if missing:
            raise ValueError(f"incomplete runtime fingerprint: {', '.join(missing)}")
        if record["architecture"] != "910B4" or record["device_model"] != "910B4-1":
            raise ValueError("unexpected worker architecture or device model")
        for key in ("image_digest", "source_revision"):
            if not re.fullmatch(r"sha256:[a-f0-9]{64}", record[key]):
                raise ValueError(f"invalid {key}")
    drift = [key for key in FINGERPRINT_FIELDS if expected[key] != actual[key]]
    if drift:
        raise ValueError(f"runtime fingerprint drift: {', '.join(drift)}")


def _field(text: str, name: str) -> str:
    matches = re.findall(rf"(?im)^[ \t]*{re.escape(name)}[ \t]*[:=][ \t]*([^\r\n]+)", text)
    if len(matches) != 1:
        raise StopRun(f"missing or ambiguous runtime field: {name}")
    return matches[0].strip()


def _container_archive(container: str, path: str) -> tarfile.TarFile:
    # docker cp to stdout also works for a stopped smoke container; never extract to disk.
    data = subprocess.check_output(DOCKER + ["cp", "-L", f"{container}:{path}", "-"], timeout=45)
    return tarfile.open(fileobj=io.BytesIO(data), mode="r:")


def _container_version(container: str, path: str) -> str:
    with _container_archive(container, path) as archive:
        files = archive.getmembers()
        if len(files) != 1 or not files[0].isfile() or files[0].size > 65536:
            raise StopRun("unexpected container version metadata")
        return _field(archive.extractfile(files[0]).read().decode(), "version")


def _source_revision(container: str) -> str:
    hashes = {}
    with _container_archive(container, "/sgl-workspace/sglang/python/sglang") as archive:
        for item in archive:
            if item.name.endswith((".py", ".cpp", ".cc", ".h", ".hpp", ".so")):
                if not item.isfile() or item.name in hashes:
                    raise StopRun("ambiguous SGLang source entry")
                hashes[item.name] = hashlib.sha256(archive.extractfile(item).read()).hexdigest()
    if "sglang/launch_server.py" not in hashes:
        raise StopRun("SGLang server entry point missing")
    return "sha256:" + hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def runtime_fingerprint(container: str) -> dict:
    if not re.fullmatch(r"rsi-910b-(smoke|graph)-[a-f0-9]{12}", container):
        raise StopRun("not an RSI service container")
    if frozenset(os.sched_getaffinity(0)) != EXPECTED_CPUS:
        raise StopRun("unexpected probe CPU affinity")
    board = run(["sudo", "-n", "npu-smi", "info", "-t", "board", "-i", "0", "-c", "0"])
    model = _field(board, "Chip Name")
    image = run(DOCKER + ["inspect", "--format", "{{.Config.Image}}", container]).strip()
    graph = container.startswith("rsi-910b-graph-")
    if image != (GRAPH_IMAGE if graph else IMAGE):
        raise StopRun("unexpected service image")
    if graph and run(DOCKER + ["inspect", "--format", "{{.Image}}", container]).strip() != GRAPH_IMAGE:
        raise StopRun("unexpected Graph image ID")
    host = Path(os.environ.get("ASCEND_HOME_PATH") or "/usr/local/Ascend/ascend-toolkit/latest")
    opp = Path(os.environ.get("ASCEND_OPP_PATH") or host / "opp")
    toolkit_info = "x86_64-linux/ascend_toolkit_install.info"
    env = {}
    for key in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH"):
        template = '{{range .Config.Env}}{{if eq (index (split . "=") 0) "' + key + '"}}{{println .}}{{end}}{{end}}'
        value = _field(run(DOCKER + ["inspect", "--format", template, container]), key)
        if not value.startswith("/usr/local/Ascend/") or ".." in Path(value).parts:
            raise StopRun(f"unexpected toolkit location: {key}")
        env[key] = value
    return {
        "architecture": model.split("-")[0], "device_model": model,
        "driver": _field(Path("/usr/local/Ascend/driver/version.info").read_text(), "Version"),
        "firmware": _field(board, "Firmware Version"),
        "host_cann": _field((host / toolkit_info).read_text(), "version"),
        "host_opp": _field((opp / "version.info").read_text(), "version"),
        "container_cann": _container_version(container, env["ASCEND_HOME_PATH"] + "/" + toolkit_info),
        "container_opp": _container_version(container, env["ASCEND_OPP_PATH"] + "/version.info"),
        "image_digest": image.rsplit("@", 1)[-1], "source_revision": _source_revision(container),
    }


def parse_cpu_list(value: str) -> frozenset[int]:
    cpus: set[int] = set()
    for item in value.strip().split(","):
        if not item:
            continue
        bounds = item.split("-", 1)
        start = int(bounds[0])
        end = int(bounds[1]) if len(bounds) == 2 else start
        if start > end:
            raise ValueError(f"invalid CPU range: {item}")
        cpus.update(range(start, end + 1))
    return frozenset(cpus)


def parse_npu_health(output: str) -> str:
    match = re.search(r"Health Status\s*:\s*([^\r\n]+)", output, re.IGNORECASE)
    if not match:
        raise ValueError("npu-smi health output has no Health Status")
    code = re.search(r"Error Code\s*:\s*([^\r\n]+)", output, re.IGNORECASE)
    if code and code.group(1).strip().upper() not in {"NA", "0", "0X0", "00000000"}:
        raise StopRun(f"NPU device error: {code.group(1).strip()}")
    return match.group(1).strip()


def parse_npu_temperature(output: str) -> float:
    match = re.search(r"Temperature\s*\(C\)\s*:\s*([0-9]+(?:\.[0-9]+)?)", output, re.IGNORECASE)
    if not match:
        raise ValueError("npu-smi temperature output has no Temperature (C)")
    return float(match.group(1))


def check_guard(health: str, temperature_c: float, cpus: frozenset[int]) -> None:
    if health.upper() != "OK":
        raise StopRun(f"NPU health is {health}")
    if not math.isfinite(temperature_c) or temperature_c < 0 or temperature_c >= STOP_TEMPERATURE_C:
        raise StopRun(f"NPU temperature reached {temperature_c}C")
    if cpus != EXPECTED_CPUS:
        raise StopRun(f"worker CPU affinity drifted: {sorted(cpus)}")


def run(args: list[str], *, timeout: float = 20, check: bool = True) -> str:
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            timeout=timeout, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {args[0]}")
    return result.stdout


def npu_sample() -> tuple[str, float, str]:
    health_text = run(["npu-smi", "info", "-t", "health", "-i", "0", "-c", "0"])
    temp_text = run(["npu-smi", "info", "-t", "temp", "-i", "0", "-c", "0"])
    return parse_npu_health(health_text), parse_npu_temperature(temp_text), health_text + "\n" + temp_text


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_graph_assets(model: Path) -> dict:
    checkpoint = ROOT.parent / "checkpoint.sha256"
    for path, expected in ((checkpoint, W8_CHECKPOINT_SHA), (W8_CLIENT, W8_CLIENT_SHA),
                           (W8_AUDIT, W8_AUDIT_SHA), (W8_INPUTS / "manifest.json", W8_DATA_SHA),
                           (W8_INPUTS / "mixed-domain-8192.json", W8_INPUT_SHA)):
        if sha256(path) != expected:
            raise StopRun(f"frozen Graph asset drift: {path.name}")
    for line in checkpoint.read_text().splitlines():
        digest, name = line.split()
        if sha256(model / name) != digest:
            raise StopRun(f"checkpoint drift: {name}")
    return dict(checkpoint_sha=W8_CHECKPOINT_SHA, client_sha=W8_CLIENT_SHA, audit_sha=W8_AUDIT_SHA,
                source_sha=W8_DATA_SHA, input_sha256=W8_INPUT_SHA)


def inspect_preflight(graph: bool = False) -> dict:
    model = Path(MODEL).resolve(strict=True)
    # Hash the weights before the final idle/health check, not between that check and launch.
    if graph:
        assets = verify_graph_assets(model)
    else:
        assets = {"input_sha256": sha256(Path(INPUT))}
        if assets["input_sha256"] != "edaf300c864baab0ccfc198c2d6ce49a6825734df35d34fa16e202172b4bc410":
            raise StopRun("frozen input digest mismatch")
    affinity = frozenset(os.sched_getaffinity(0))
    health, temperature, raw_npu = npu_sample()
    check_guard(health, temperature, affinity)
    if "No running processes found in NPU 0" not in run(["npu-smi", "info"]):
        raise StopRun("device 0 is busy or exclusive access could not be verified")
    image = GRAPH_IMAGE if graph else IMAGE
    field = "{{.Id}}" if graph else "{{index .RepoDigests 0}}"
    image_digest = run(DOCKER + ["image", "inspect", "--format", field, image]).strip()
    if image_digest != image:
        raise StopRun(f"SGLang image identity mismatch: {image_digest}")
    shards = sorted(model.glob("*.safetensors"))
    if len(shards) != 10:
        raise StopRun(f"expected 10 model shards, found {len(shards)} in {model}")
    available_kb = int(run(["awk", "/^MemAvailable:/ {print $2}", "/proc/meminfo"]).strip())
    if available_kb < 48 * 1024 * 1024:
        raise StopRun(f"MemAvailable below 48 GiB: {available_kb} KiB")
    if run(["ss", "-Hlt", "sport", "=", f":{PORT}"]).strip():
        raise StopRun(f"TCP port {PORT} is occupied")
    return {
        "host": run(["hostname"]).strip(),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "affinity": CPUSET,
        "actual_cpus": sorted(affinity),
        "health": health,
        "temperature_c": temperature,
        "npu_sample": raw_npu,
        "image": image_digest,
        "model_realpath": str(model),
        "model_shards": [{"name": item.name, "size": item.stat().st_size} for item in shards],
        **assets,
        "mem_available_kib": available_kb,
        "port": PORT,
    }


def request_json(path: str, payload: dict | None = None, timeout: float = 5) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if data is None else {"Content-Type": "application/json"}
    request = Request(f"http://127.0.0.1:{PORT}{path}", data=data, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def request_health(timeout: float = 5) -> int:
    request = Request(f"http://127.0.0.1:{PORT}/health")
    with urlopen(request, timeout=timeout) as response:
        return response.status


def sample_guard(container: str, directory: Path) -> dict:
    health, temperature, raw = npu_sample()
    # PID 0 in the monitoring thread would only check that thread, not the main worker.
    affinity = frozenset(os.sched_getaffinity(os.getpid()))
    with (directory / "npu.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(raw=raw, health=health, temperature_c=temperature,
                                     actual_cpus=sorted(affinity), monotonic_s=time.monotonic())) + "\n")
    check_guard(health, temperature, affinity)
    cpuset = run(DOCKER + ["inspect", "--format", "{{.HostConfig.CpusetCpus}}", container]).strip()
    if parse_cpu_list(cpuset) != EXPECTED_CPUS:
        raise StopRun(f"container cpuset drifted: {cpuset}")
    top = run(DOCKER + ["top", container, "-eo", "pid,comm"])
    pids = [line.split()[0] for line in top.splitlines()[1:] if line.split() and line.split()[0].isdigit()]
    live = []
    for pid in pids:
        try:
            actual = frozenset(os.sched_getaffinity(int(pid)))
        except ProcessLookupError:
            # A short-lived compiler may exit between docker top and sched_getaffinity.
            continue
        if actual != EXPECTED_CPUS:
            raise StopRun(f"container PID {pid} affinity drifted: {sorted(actual)}")
        live.append(pid)
    if not live:
        raise StopRun("no live service processes")
    sample = dict(health=health, temperature_c=temperature, container_cpuset=cpuset,
                  process_allowed_cpus=CPUSET, pids=live, monotonic_s=time.monotonic())
    with (directory / "monitor.jsonl").open("a") as stream:
        stream.write(json.dumps(sample) + "\n")
    return sample


def server_command(graph: bool) -> str:
    server = ["python3", "-u", "-m", "sglang.launch_server", "--model-path", "/model",
              "--quantization", "modelslim", "--host", "127.0.0.1", "--port", str(PORT),
              "--tp-size", "1", "--max-running-requests", "16" if graph else "4",
              "--chunked-prefill-size", "4096", "--disable-radix-cache"]
    if not graph:
        server.append("--disable-cuda-graph")
    server.extend(["--dtype", "bfloat16", "--device", "npu", "--random-seed", "42"])
    if graph:
        server.extend(["--max-total-tokens", "517504", "--decode-log-interval", "1", "--cuda-graph-bs-decode",
                       *map(str, range(1, 17)), "--disable-cuda-graph-padding"])
    return "export PYTHONPATH=/tmp:$PYTHONPATH; exec " + shlex.join(server)


def verify_graph_manifest(manifest: dict) -> None:
    expected = dict(cell=GRAPH_CELL, scope="quick", domain="mixed-domain", image=GRAPH_IMAGE,
                    input_sha=W8_INPUT_SHA, population_sha=W8_POPULATION_SHA,
                    client_sha=W8_CLIENT_SHA, source_sha=W8_DATA_SHA)
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise StopRun(f"Graph C8 manifest drift: {key}")


def verify_graph_outputs(audit: dict) -> None:
    outputs = audit.get("outputs")
    if (audit.get("full") is not True or not isinstance(outputs, list) or len(outputs) != GRAPH_CELL["requests"]
            or not all(isinstance(item, str) and re.fullmatch("[a-f0-9]{64}", item) for item in outputs)
            or hashlib.sha256("".join(outputs).encode()).hexdigest() != GRAPH_OUTPUT_POPULATION_SHA
            or audit.get("output_population_sha") != GRAPH_OUTPUT_POPULATION_SHA):
        raise StopRun("Graph output population differs from frozen correctness reference")


def run_graph_cell(container: str, directory: Path, stop: threading.Event) -> dict:
    cell = directory / "cell"
    argv = ["taskset", "-c", CPUSET, sys.executable, "-I", str(W8_CLIENT), str(W8_INPUTS), str(cell),
            container, "8192", "8", "--domain", "mixed-domain", "--quick-output", "1024"]
    (directory / "client.json").write_text(json.dumps(argv, indent=2))
    if stop.is_set() or sha256(W8_CLIENT) != W8_CLIENT_SHA:
        raise StopRun("Graph client not admitted")
    deadline = time.monotonic() + 600
    with (directory / "client.log").open("x") as log:
        client = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            while client.poll() is None:
                if stop.is_set() or time.monotonic() >= deadline:
                    raise StopRun("Graph client interrupted or timed out")
                if frozenset(os.sched_getaffinity(client.pid)) != EXPECTED_CPUS:
                    raise StopRun("Graph client CPU affinity drifted")
                stop.wait(0.25)
        finally:
            if client.poll() is None:
                client.kill()
                client.wait()
    if stop.is_set() or client.returncode != 0:
        raise StopRun(f"Graph client stopped: {client.returncode}")
    verify_graph_manifest(json.loads((cell / "manifest.json").read_bytes()))
    if sha256(W8_AUDIT) != W8_AUDIT_SHA or sha256(W8_CLIENT) != W8_CLIENT_SHA:
        raise StopRun("Graph audit code drift")
    # The existing audit uses asserts. Run it in an isolated, non-optimized interpreter.
    audit = run([sys.executable, "-I", "-B", "-c", """
import json, subprocess, sys
from pathlib import Path
sys.path.append(sys.argv[1])
from audit_service_stream import audit
info = json.loads(subprocess.check_output(['sudo', '-n', 'docker', 'inspect', sys.argv[3]]))[0]
print(json.dumps(audit(Path(sys.argv[2]), info, require_full=True, graph=True)))
""", str(W8_AUDIT.parent), str(cell), container])
    (directory / "audit.json").write_text(audit)
    report = json.loads(audit)
    verify_graph_outputs(report)
    return dict(status="graph_c8_audited", correctness_passed=True, client_affinity=CPUSET, cell=GRAPH_CELL,
                correctness_reference_sha=GRAPH_OUTPUT_POPULATION_SHA, output_population_sha=report["output_population_sha"])


def run_service(*, graph: bool) -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    lease = ROOT / "device-0.lease"
    lease_fd = os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    profile = "graph" if graph else "smoke"
    image = GRAPH_IMAGE if graph else IMAGE
    container_name = f"rsi-910b-{profile}-{uuid.uuid4().hex[:12]}"
    run_dir = ROOT / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(mode=0o700)
    container_started = False
    stop_event = threading.Event()
    monitor_thread = None
    sample_lock = threading.Lock()
    monitor_error: list[str] = []
    worker = {"run_id": run_dir.name, "started_at": datetime.now(timezone.utc).isoformat(), "status": "running",
              "container": container_name, "performance_claim": False, "retries": 0}
    return_code = 1
    try:
        os.write(lease_fd, json.dumps({"pid": os.getpid(), "run_id": run_dir.name}).encode())
        os.fsync(lease_fd)
        preflight = inspect_preflight(graph)
        (run_dir / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
        docker = ["sudo", "-n", "docker"]
        shell_command = server_command(graph)
        launch = docker + ["run", "-d", "--pull=never", "--name", container_name, "--network", "host",
                  "--cpuset-cpus", CPUSET, "--shm-size", "8g", "--ulimit", "memlock=-1:-1",
                  "--device", "/dev/davinci0", "--device", "/dev/davinci_manager", "--device", "/dev/devmm_svm",
                  "--device", "/dev/hisi_hdc", "--memory", "48g", "--memory-swap", "48g",
                  "-e", "ASCEND_RT_VISIBLE_DEVICES=0", "-e", "SGLANG_MAMBA_SSM_DTYPE=bfloat16",
                  "-v", "/usr/local/Ascend/driver:/usr/local/Ascend/driver:ro",
                  "-v", f"{preflight['model_realpath']}:/model:ro", "-v", f"{run_dir}:/evidence",
                  "--entrypoint", "/bin/bash", image, "-lc", shell_command]
        (run_dir / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        container_started = True
        run(launch, timeout=40)

        def monitor() -> None:
            while not stop_event.wait(2):
                try:
                    with sample_lock:
                        sample_guard(container_name, run_dir)
                except Exception as error:
                    monitor_error.append(str(error))
                    stop_event.set()
                    try:
                        run(docker + ["stop", "-t", "10", container_name], timeout=20)
                    except Exception as stop_error:
                        monitor_error.append(str(stop_error))
                    return

        monitor_thread = threading.Thread(target=monitor, daemon=True)
        monitor_thread.start()
        fingerprint = runtime_fingerprint(container_name)
        (run_dir / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
        validate_fingerprint(GRAPH_RUNTIME if graph else FROZEN_RUNTIME, fingerprint)
        deadline = time.monotonic() + STARTUP_TIMEOUT_S
        while time.monotonic() < deadline and not stop_event.is_set():
            state = run(docker + ["inspect", "--format", "{{.State.Running}}", container_name], timeout=10).strip()
            if state != "true":
                raise StopRun(f"SGLang container exited during startup: {state}")
            try:
                if request_health(timeout=4) == 200:
                    break
            except Exception:
                time.sleep(4)
        else:
            raise StopRun("SGLang health endpoint did not become ready before timeout or guard stop")
        if monitor_error:
            raise StopRun(monitor_error[0])

        with sample_lock:
            sample_guard(container_name, run_dir)
        if stop_event.is_set():
            raise StopRun("monitor stopped the experiment")

        if graph:
            worker.update(run_graph_cell(container_name, run_dir, stop_event))
        else:
            input_ids = json.loads(Path(INPUT).read_text())[0]
            payload = {"input_ids": input_ids, "sampling_params": {"temperature": 0, "max_new_tokens": 4}}
            request_started = time.monotonic()
            response = request_json("/generate", payload, timeout=180)
            latency_s = time.monotonic() - request_started
            output_ids = response.get("output_ids", [])
            if not output_ids:
                raise StopRun("fixed-input generation returned no output tokens")
            (run_dir / "response.json").write_text(json.dumps(response, indent=2) + "\n")
            worker.update(status="smoke_passed", output_token_count=len(output_ids), request_latency_s=latency_s)
        with sample_lock:
            worker.update(sample_guard(container_name, run_dir))
        return_code = 0
    except Exception as error:
        worker.update({"status": "stopped", "stop_reason": str(error)})
        return_code = 1
    finally:
        stop_event.set()
        if monitor_thread is not None and monitor_thread.ident is not None:
            monitor_thread.join()
        if monitor_error:
            worker.update(status="stopped", stop_reason=monitor_error[0])
            return_code = 1
        if container_started:
            try:
                if not monitor_error or len(monitor_error) > 1:
                    run(DOCKER + ["stop", "-t", "20", container_name], timeout=30)
                state = run(DOCKER + ["inspect", "--format", "{{.State.Status}}", container_name]).strip()
                if state != "exited":
                    raise StopRun(f"container stop not confirmed: {state}")
                (run_dir / "container.json").write_text(json.dumps(dict(name=container_name, state=state, image=image)))
                (run_dir / "server.log").write_text(run(DOCKER + ["logs", container_name], timeout=30))
            except Exception as error:
                worker.update(status="stopped", cleanup_error=str(error))
                worker.setdefault("stop_reason", "container cleanup or evidence capture failed")
                return_code = 1
        worker["human_recovery_required"] = return_code != 0
        worker["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            (run_dir / "result.json").write_text(json.dumps(worker, indent=2) + "\n")
            owned = os.fstat(lease_fd)
        finally:
            os.close(lease_fd)
        if return_code == 0:
            try:
                owner = json.loads(lease.read_bytes())
                if (not os.path.samestat(owned, lease.lstat())
                        or owner != {"pid": os.getpid(), "run_id": run_dir.name}):
                    raise StopRun("lease ownership changed")
                lease.unlink()
            except (OSError, ValueError, StopRun) as error:
                worker.update(status="stopped", human_recovery_required=True,
                              stop_reason="lease release failed", cleanup_error=str(error))
                (run_dir / "result.json").write_text(json.dumps(worker, indent=2) + "\n")
                return_code = 1
    print(json.dumps({"result": worker, "evidence_dir": str(run_dir)}, indent=2), flush=True)
    return return_code


def run_smoke() -> int:
    return run_service(graph=False)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--probe-only":
        measured = runtime_fingerprint(sys.argv[2])
        print(json.dumps(measured, indent=2))
        validate_fingerprint(GRAPH_RUNTIME if sys.argv[2].startswith("rsi-910b-graph-") else FROZEN_RUNTIME, measured)
    elif sys.argv[1:] == ["--graph-c8"]:
        sys.exit(run_service(graph=True))
    elif len(sys.argv) == 1:
        sys.exit(run_smoke())
    else:
        sys.exit("expected no arguments, --graph-c8 or --probe-only <service-container>")
