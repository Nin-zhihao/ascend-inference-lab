"""Plot measured service-method costs against physical cold misses, at equal residency."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

p = (
    Path(__file__).resolve().parents[1]
    / "evidence/v2-dec11-qualification/calibrated-cost-pair.4Wif2U"
)
rows = [json.loads(x) for x in (p / "pairs.jsonl").read_bytes().splitlines()]
assert len(rows) == 60
fig, axes = plt.subplots(
    2, 2, figsize=(9, 6), sharex=True, sharey=True, layout="constrained"
)
colors = {"cpu-eager": "#973f27", "mapped-eager": "#236d92", "mapped-graph": "#158562"}
for line, split in zip(axes, ["tune", "heldout"]):
    for ax, c in zip(line, [8, 16]):
        group = [r for r in rows if r["split"] == split and r["rows"] == c]
        assert len(group) == 15
        for k, color in colors.items():
            ax.scatter(
                [r["unique_cold"] for r in group],
                [r["p50_us"][k] / 1000 for r in group],
                s=28,
                alpha=0.72,
                color=color,
                marker={"cpu-eager": "o", "mapped-eager": "^", "mapped-graph": "s"}[k],
            )
        ax.set_title(f"{split.capitalize()} · C{c}")
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
for ax in axes[-1]:
    ax.set_xlabel("Unique cold experts per layer step")
for ax in axes[:, 0]:
    ax.set_ylabel("Median layer latency (ms)")
labels = {
    "cpu-eager": "CPU cold + NPU hot (eager)",
    "mapped-eager": "Mapped paging (eager)",
    "mapped-graph": "Mapped paging (graph)",
}
fig.legend(
    handles=[
        Line2D([], [], linestyle="", marker=m, color=colors[k], label=labels[k])
        for k, m in zip(colors, ["o", "^", "s"])
    ],
    loc="outside lower center",
    ncol=3,
    frameon=False,
)
fig.suptitle("W8 decode · 128 resident slots · 100 timed calls per method and route")
fig.savefig(p / "crossover.png", dpi=180)
