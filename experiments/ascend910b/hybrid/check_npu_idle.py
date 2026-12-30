"""Fail unless npu-smi's NPU 0 process table explicitly reports idle."""
import re
import sys
from pathlib import Path


def npu0_is_idle(report: str) -> bool:
    in_process_table = False
    saw_idle = False
    for line in report.splitlines():
        if "Process id" in line and "Process name" in line:
            in_process_table = True
            continue
        if not in_process_table:
            continue
        if "No running processes found in NPU 0" in line:
            saw_idle = True
            continue
        # npu-smi 26.x formats the process-table row as NPU, chip, PID.
        if re.match(r"^\|\s*0\s+\d+\s+\|\s*\d+\s+\|", line):
            return False
    return saw_idle


if __name__ == "__main__":
    report = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
    if not npu0_is_idle(report):
        raise SystemExit("NPU 0 process table is occupied or could not be verified idle")
