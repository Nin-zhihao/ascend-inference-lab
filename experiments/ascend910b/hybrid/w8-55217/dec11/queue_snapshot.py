"""Read-only experiment queue snapshot. Resolve actual container and child for each process."""

import json, subprocess
from pathlib import Path

root = Path("/home/labuser/workspace/strata-w8-55217")
jobs = set(
    "qualify_h_cal_g1.sh qualify_dec11_ladder.sh run_link_contention.sh run_cpu_tile.sh run_v030_import.sh qualify_dec11_soak.sh run_k_chunk_layers.sh qualify_graph_primary.sh run_small_gather_layer.sh audit_stock_b0_p.sh qualify_graph_g2.sh run_paired_k_p.sh qualify_graph_formal.sh qualify_dec11_capacity.sh run_compact_h_layers.sh qualify_gather_mode_pair.sh run_all_hit_ab.sh".split()
)
procs = {}
for p in Path("/proc").glob("[0-9]*"):
    try:
        cmd = p.joinpath("cmdline").read_bytes().split(b"\0")
        args = [x.decode(errors="replace") for x in cmd if x]
        stat = p.joinpath("stat").read_text().rsplit(")", 1)[1].split()
        procs[int(p.name)] = (int(stat[1]), args)
    except (PermissionError, FileNotFoundError, ProcessLookupError):
        continue
r = []
for pid, (_, args) in procs.items():
    if len(args) < 2 or args[0] != "bash" or args[1] not in jobs:
        continue
    children = [(n, a) for n, (pp, a) in procs.items() if pp == pid]
    r.append(
        dict(
            pid=pid,
            runner=args[1],
            waiting_for_board=any(a and a[0] == "flock" for n, a in children),
            children=[
                {
                    "pid": n,
                    "name": a[0] if a else None,
                    "script": a[1]
                    if len(a) > 1 and a[1].endswith((".sh", ".py"))
                    else None,
                }
                for n, a in children
            ],
        )
    )
services = (
    subprocess.check_output(
        [
            "sudo",
            "-n",
            "docker",
            "ps",
            "--filter",
            "name=strata-",
            "--format",
            "{{.Names}} {{.ID}}",
        ]
    )
    .decode()
    .splitlines()
)
snapshot = dict(runners=sorted(r, key=lambda x: x["pid"]), containers=services)
print(json.dumps(snapshot, indent=2))
