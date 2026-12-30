"""Plan commands locally or execute one operator-pinned invocation on the worker."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock

from .worker_remote import CPUSET


@dataclass(frozen=True)
class CommandSpec:
    name: str
    script: str
    requires_npu: bool


COMMANDS = {
    "benchmark": CommandSpec("benchmark", "experiments/ascend910b/benchmark.py", True),
    "audit": CommandSpec("audit", "experiments/ascend910b/audit_run.py", False),
    "profile-summary": CommandSpec("profile-summary", "experiments/ascend910b/profile_summarize.py", False),
    "smoke": CommandSpec("smoke", "experiments/ascend910b/rsi/worker_remote.py", True),
    "graph-c8": CommandSpec("graph-c8", "experiments/ascend910b/rsi/worker_remote.py", True),
}


def _path(value: str, base: Path, *, json_file: bool = False) -> None:
    if not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", part) and not part.endswith(".")
               for part in value.split("/")):
        raise ValueError("expected a relative artifact path")
    path = base / value
    if path.resolve() != path or (json_file and path.suffix != ".json"):
        raise ValueError("linked or unsupported artifact path")


def _validate_arguments(command: str, args: list[str], base: Path, *, complete: bool) -> None:
    if any(not isinstance(arg, str) for arg in args):
        raise ValueError("expected string arguments")
    if command in {"smoke", "graph-c8"}:
        if args:
            raise ValueError(f"{command} accepts no arguments")
        return
    if command == "profile-summary":
        if len(args) != 2:
            raise ValueError("expected trace directory and summary file")
        _path(args[0], base)
        _path(args[1], base, json_file=True)
        return
    if command == "audit":
        if len(args) != 3 or args[1] != "--inputs":
            raise ValueError("expected audit directory and --inputs")
        _path(args[0], base)
        _path(args[2], base, json_file=True)
        return
    if len(args) % 2:
        raise ValueError("expected benchmark option pairs")
    options = dict(zip(args[::2], args[1::2]))
    if len(options) * 2 != len(args):
        raise ValueError("duplicate benchmark option")
    for key, value in options.items():
        if key in {"--requests", "--concurrency", "--output-tokens"}:
            if not re.fullmatch(r"[1-9][0-9]{0,8}", value) or (key == "--output-tokens" and int(value) < 2):
                raise ValueError("invalid benchmark count")
        elif key in {"--inputs", "--freeze", "--output"}:
            _path(value, base, json_file=key != "--output")
        else:
            raise ValueError("unsupported benchmark option")
    if complete and not {"--inputs", "--freeze", "--output", "--requests", "--concurrency"} <= options.keys():
        raise ValueError("incomplete benchmark invocation")
    if "--requests" in options and int(options["--requests"]) < int(options.get("--concurrency", "1")):
        raise ValueError("requests below concurrency")


class DryRunRunner:
    def __init__(self, project_root: str | Path):
        self.root = Path(project_root).resolve()

    def plan(self, command: str, args: list[str] | None = None) -> dict:
        if command not in COMMANDS:
            raise ValueError("command is not registered")
        spec = COMMANDS[command]
        script = (self.root / spec.script).resolve()
        if script != self.root / spec.script or not script.is_file():
            raise ValueError(f"registered script missing or outside project: {spec.script}")
        args = list(args or [])
        _validate_arguments(command, args, self.root, complete=False)
        return {
            "runner": "dry-run",
            "executed": False,
            "command": spec.name,
            "script": spec.script,
            "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "arguments": args,
            "requires_npu": spec.requires_npu,
            "remote_access": False,
        }


class AllowlistRunner:
    """Created by the trusted controller, never deserialized from an Agent request."""

    def __init__(self, project_root: Path, run_dir: Path, command: str, approved_args: list[str]):
        if command == "benchmark":
            raise ValueError("benchmark requires the guarded service workflow")
        self.planner = DryRunRunner(project_root)
        self.base = run_dir.resolve(strict=True)
        self.approved = self.planner.plan(command, approved_args)
        _validate_arguments(command, self.approved["arguments"], self.base, complete=True)
        self._started = Lock()

    def execute(self, command: str, args: list[str]) -> dict:
        if command != self.approved["command"] or args != self.approved["arguments"]:
            raise ValueError("unapproved or consumed invocation")
        plan = self.planner.plan(command, args)
        if plan != self.approved:
            raise ValueError("registered script changed")
        _validate_arguments(command, plan["arguments"], self.base, complete=True)
        if any(p.is_symlink() or p.resolve() != p for p in self.base.rglob("*")):
            raise ValueError("run directory contains linked artifacts")
        if command == "audit" and (self.base / args[0] / "audit.json").exists():
            raise FileExistsError("audit already present")
        argv = [sys.executable, "-I", str(self.planner.root / plan["script"]), *plan["arguments"]]
        if command == "graph-c8":
            argv.append("--graph-c8")
        if plan["requires_npu"] or sys.platform.startswith("linux"):
            argv = ["taskset", "-c", CPUSET, *argv]
        if not self._started.acquire(blocking=False):
            raise ValueError("consumed invocation")
        # No inherited SSH, provider or cloud credentials; keep stdout on the trusted side.
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "LANG", "ASCEND_HOME_PATH", "ASCEND_OPP_PATH")
               if k in os.environ}
        result = subprocess.run(argv, cwd=self.base, env=env, stdin=subprocess.DEVNULL,
                                capture_output=True, shell=False, check=False)
        return {**plan, "runner": "allowlist", "executed": True, "exit_code": result.returncode,
                "status": "ok" if result.returncode == 0 else "stopped"}


def run_queue(approved: list[AllowlistRunner]) -> dict:
    """Consume one batch in order; a stop abandons every unscheduled invocation."""
    results = []
    for runner in approved:
        try:
            result = runner.execute(runner.approved["command"], runner.approved["arguments"])
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            result = {"status": "stopped", "reason": type(error).__name__}
        results.append(result)
        if result["status"] != "ok":
            return {"status": "stopped", "results": results, "cancelled": len(approved) - len(results),
                    "retries": 0, "human_recovery_required": True}
    return {"status": "ok", "results": results, "cancelled": 0, "retries": 0}
