"""Per-primary acceptance and crossover metrics: calculate only from real completed service cells."""

import argparse, json, math, statistics
from pathlib import Path
from audit_service_stream import audit as audit_stream
from audit_g4_capacity import runtime_pools


def gate(primary):
    good = [
        r
        for r in primary
        if r["ratios"]["throughput"] >= 1.10
        and max(r["ratios"][k] for k in ("ttft", "tpot_ms", "e2e")) <= 1.05
    ]
    floor = all(
        r["ratios"]["throughput"] >= 0.90
        and max(r["ratios"][k] for k in ("ttft", "tpot_ms", "e2e")) <= 1.10
        for r in primary
    )
    return dict(
        above_target=[(r["input"], r["c"]) for r in good],
        all_meet_floor=floor,
        pass_g3=len(good) >= 2 and any(r["c"] == 8 for r in good) and floor,
    )


def check_cell(folder, info, n, c, domain):
    m = json.loads((folder / "manifest.json").read_bytes())
    primary = n in (8192, 16384) and c in (8, 16)
    expected = max(200, 20*c) if primary else max(30, 5*c)
    assert m['scope'] == 'formal' and m['domain'] == domain
    assert (m['cell']['input_tokens'], m['cell']['output_tokens'], m['cell']['concurrency'],
            m['cell']['requests'], m['cell']['primary']) == (n, 1024, c, expected, primary)
    v = audit_stream(folder, info)
    metrics = dict(throughput=v['committed_tok_s'], **v['p95'])
    return metrics, v


def audit(root, order, reuse=False):
    roles = ["base", "candidate", "candidate", "base", "base", "candidate"]
    dirs = order.read_text().splitlines()
    assert len(dirs) == 6
    arms = {k: [] for k in set(roles)}
    imgs = {}
    ids = set()
    prior = ""
    lineups = []
    pool_layouts = set()
    commands = set()
    for role, line in zip(roles, dirs):
        tag, name = line.split()
        assert role == tag
        run = root / name
        info = json.loads((run / "container.json").read_text())[0]
        stop = (run / "npu-after.txt").read_text()
        assert (
            "No running processes found in NPU 0" in stop
            and not info["State"]["OOMKilled"]
            and info["Id"] not in ids
            and info["Created"] > prior
        )
        prior = info["Created"]
        ids.add(info["Id"])
        imgs.setdefault(role, info["Image"])
        assert info["Image"] == imgs[role]
        cmd = str(info["Config"]["Cmd"])
        assert (
            "--cuda-graph-bs-decode" in cmd
            and "--disable-cuda-graph " not in cmd
            and "--forward-hooks" not in cmd
            and "--speculative-" not in cmd
            and info["HostConfig"]["Memory"]
            == info["HostConfig"]["MemorySwap"]
            == 48 * 2**30
        )
        pool_layouts.add(tuple(sorted(runtime_pools((run/'server.log').read_text()).items())))
        commands.add(tuple(info['Config']['Cmd']))
        if role == 'candidate':
            if reuse:
                assert 'STRATA_W8_REUSE_PREFILL=1' in info['Config']['Env']
            assert {'STRATA_W8_PUBLISH_PREFILL=1','STRATA_W8_GATHER_WAVE=1','STRATA_W8_DEVICE_PAGER=1',
                    'STRATA_W8_PAGED_SLOTS=160','STRATA_W8_SLOT_PLAN_SHA256=5dda064a2fe26843a274d09cc89a2a5c6a53aa61de4e078440f838127967fe7f'} <= set(info['Config']['Env'])
        mount = next(x for x in info["Mounts"] if x["Destination"] == "/model")
        lineups.append((mount["Source"], mount["RW"]))
        arms[role].append((run, info))
    assert (
        imgs
        == dict(
            base="sha256:9bb457f08c8f576f68c67ff1b2518681a971ba75dee611da4f57979f235ee802",
            candidate=("sha256:3b55ad41910c2e3e8af3aadf297d98310f5d63f8144b3eb692d9d541e27c72a5" if reuse else "sha256:8f04d5fc236db8f04cfb41ee25b823d79f1de78c6a0bc1ef11d85e2cbff073bc"),
        )
        and len(set(lineups)) == len(pool_layouts) == len(commands) == 1
        and not lineups[0][1]
    )
    out = {}
    for domain in ("mixed-domain", "same-domain"):
        cells = []
        for n in (1024, 2048, 4096, 8192, 16384, 32768):
            for c in (1, 2, 4, 8, 16):
                values = {}
                seals = set()
                by_role = {r: [] for r in arms}
                for role in arms:
                    values[role] = []
                    for run, info in arms[role]:
                        val, detail = check_cell(
                            run / "cells" / domain / f"{n}-c{c}", info, n, c, domain
                        )
                        values[role].append(val)
                        seals.add(detail["seal"])
                        by_role[role].append(detail)
                assert len(seals) == 1
                ratios = {
                    k: [
                        b[k] / a[k] for a, b in zip(values["base"], values["candidate"])
                    ]
                    for k in values["base"][0]
                }
                cells.append(
                    dict(
                        input=n,
                        c=c,
                        primary=n in (8192, 16384) and c in (8, 16),
                        ratios={k: statistics.median(v) for k, v in ratios.items()},
                        paired_ratio_range={
                            k: [min(v), max(v)] for k, v in ratios.items()
                        },
                        rounds=values,
                        output_differences_by_round=[sum(x != y for x,y in zip(a['outputs'], b['outputs'], strict=True)) for a,b in zip(by_role['base'], by_role['candidate'])],
                        actual_decode={role:[v['shape'] for v in runs] for role,runs in by_role.items()},
                        steady_decode={role:[v['steady_decode'] for v in runs] for role,runs in by_role.items()},
                    )
                )
        out[domain] = dict(cells=cells, result=gate([r for r in cells if r["primary"]]))
    return dict(
        boundary="Per-process committed token/s and request P95, median of three paired ratios; ranges describe observed rounds, not confidence intervals. Mixed domain adjudicates G3, same domain diagnostic.",
        images=imgs,
        actual_pools=dict(next(iter(pool_layouts))),
        domains=out,
        pass_g3=out["mixed-domain"]["result"]["pass_g3"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("order", type=Path)
    print(json.dumps(audit(Path.cwd(), p.parse_args().order), indent=2))
