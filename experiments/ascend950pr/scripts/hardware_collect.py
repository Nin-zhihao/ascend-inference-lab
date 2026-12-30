"""Ascend 950 hardware probe and safe micro-benchmark collector."""
import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / "configs/hardware.json").read_text(encoding="utf-8"))


def run(*args, timeout=30):
    try:
        p = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
        return {"command": list(args), "exit_code": p.returncode,
                "stdout": p.stdout, "stderr": p.stderr}
    except FileNotFoundError as exc:
        return {"command": list(args), "exit_code": None, "stdout": "",
                "stderr": str(exc)}
    except subprocess.TimeoutExpired as exc:
        return {"command": list(args), "exit_code": "timeout",
                "stdout": exc.stdout or "", "stderr": exc.stderr or ""}


def command_exists(name):
    return shutil.which(name) is not None


def probe(out):
    commands = [
        ("date", "-Is"), ("uname", "-a"), ("lscpu",), ("numactl", "-H"),
        ("numastat", "-m"), ("lsblk", "-o", "NAME,MODEL,SIZE,ROTA,TYPE,MOUNTPOINT,FSTYPE"),
        ("df", "-h", "/data"), ("cat", "/proc/meminfo"), ("cat", "/proc/iomem"),
        ("lspci", "-vv"), ("npu-smi", "info"), ("npu-smi", "-v"),
        ("hccn_tool", "-h"),
        ("/usr/local/Ascend/cann-9.3.0.P257/bin/msprof", "--help"),
    ]
    out["commands"] = [run(*c, timeout=60) for c in commands]
    out["tools"] = {n: command_exists(n) for n in
                     ("npu-smi", "hccn_tool", "lspci", "numactl", "numastat",
                      "fio", "perf", "dd", "iostat", "stress-ng", "iotop", "msprof")}


def msprof_command(output, duration, pid=None):
    """Build the CANN-matched command; execution is only valid with a live NPU app."""
    exe = CFG["msprof"]
    opts = CFG["msprof_options"]
    args = [exe, f"--output={output}", f"--duration={duration}",
            f"--aic-metrics={opts['aic_metrics']}",
            f"--task-memory={opts['task_memory']}",
            f"--sys-profiling={opts['sys_profiling']}",
            f"--sys-interconnection-profiling={opts['sys_interconnection_profiling']}",
            f"--sys-io-profiling={opts['sys_io_profiling']}",
            f"--hccl={opts['hccl']}", f"--host-sys={opts['host_sys']}"]
    if pid is not None:
        args += ["--dynamic=on", f"--pid={pid}"]
    return args


def direct_io(path, size_mib):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    target = path / "io-test.bin"
    size = size_mib * 1024 * 1024
    result = {"path": str(path), "size_mib": size_mib}
    if not command_exists("dd"):
        result["status"] = "UNAVAILABLE"
        result["reason"] = "dd not installed"
        return result
    blocks = size // (16 * 1024 * 1024)
    write = run("dd", "if=/dev/zero", f"of={target}", "bs=16M",
                f"count={blocks}", "oflag=direct", timeout=300)
    read = run("dd", f"if={target}", "of=/dev/null", "bs=16M",
               "iflag=direct", timeout=300)
    result.update(status="PASSED" if write["exit_code"] == 0 and read["exit_code"] == 0 else "FAILED",
                  write=write, read=read)
    try:
        target.unlink()
    except FileNotFoundError:
        pass
    return result


def collect(out_dir, duration):
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {"run_id": out_dir.name, "started_at": dt.datetime.now(dt.timezone.utc).isoformat(),
           "host": platform.node(), "python": sys.version, "config": CFG}
    probe(out)
    out["msprof"] = {"status": "AVAILABLE" if out["tools"].get("msprof", False) else "UNAVAILABLE",
                     "command_template": msprof_command("<output>", "<duration>", "<pid>")}
    out["ssd_direct_io"] = direct_io(CFG["ssd_path"], CFG["ssd_size_mib"])
    samples = []
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        samples.append({"time": time.time(),
                        "npu": run("npu-smi", "info", timeout=10),
                        "metrics": run("curl", "-fsS", CFG["url"] + "/metrics", timeout=10),
                        "stat": run("cat", "/proc/stat", timeout=10),
                        "meminfo": run("cat", "/proc/meminfo", timeout=10),
                        "diskstats": run("cat", "/proc/diskstats", timeout=10)})
        time.sleep(CFG["sample_interval_seconds"])
    out["samples"] = samples
    out["finished_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out_dir / "hardware_raw.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", default=str(BASE / "results"))
    args = parser.parse_args()
    out_dir = Path(args.output_root) / args.run_id
    if args.dry_run:
        print(json.dumps({"output": str(out_dir), "tools": {n: command_exists(n) for n in
            ("npu-smi", "hccn_tool", "lspci", "numactl", "numastat", "fio", "dd", "iotop", "msprof")}}, indent=2))
        return
    collect(out_dir, args.duration)
    print(out_dir)


if __name__ == "__main__":
    main()
