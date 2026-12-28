"""Regenerate the two panels directly from Phase 2 result files."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = Path(__file__).resolve().parent
results = here.parents[1] / "results"
arms = json.loads((results / "week27_methods/refresh.json").read_text())
methods = json.loads((results / "week27_methods/statistics.json").read_text())["arms"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a7b8bf",
        "text.color": "#183946",
        "pdf.fonttype": 42,
    }
)
fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.55), layout="constrained")
x = ["Extra SFT", "Letter KL", "GRPO", "Hybrid"]
runs = [
    methods[name + "-123"]["equal_prompts"] for name in ("sft", "opd", "grpo", "hybrid")
]
for key, sign, color in [("corrected", 1, "#067760"), ("regressed", -1, "#ba5129")]:
    bars = a.barh(x, [sign * r[key] for r in runs], height=0.6, color=color)
    a.bar_label(bars, labels=[str(r[key]) if r[key] else "" for r in runs], padding=2)
a.axvline(0, color="#183946", lw=0.7)
a.invert_yaxis()
a.set_xlim(
    -max(r["regressed"] for r in runs) - 2, max(r["corrected"] for r in runs) + 2
)
a.set_xticks([-8, -4, 0, 4, 8], ["8", "4", "0", "4", "8"])
a.set_xlabel("Losses        |        Gains")
a.set_title(
    "A    Changed correctness, seed 123", loc="left", fontsize=10, fontweight="bold"
)
for seed, c, m, offset in [
    (123, "#b04927", "o", -0.065),
    (456, "#1859a5", "D", 0),
    (789, "#067760", "s", 0.065),
]:
    y = [
        arms[f"3B-{mode}-reverse-{seed}"]["after"]
        for mode in ["fixed", "periodic", "online"]
    ]
    b.plot([i + offset for i in range(3)], y, label=seed, color=c, marker=m, lw=1.6)
b.set_xticks(range(3), ["Fixed", "Every 4", "Every step"])
baseline = runs[0]["before"]
low = min([baseline] + [arm["after"] for arm in arms.values()])
high = max([baseline] + [arm["after"] for arm in arms.values()])
b.set_yticks(range(low, high + 1))
b.axhline(baseline, ls="--", lw=0.8, color="#738487")
b.set_ylim(low - 0.35, high + 1.1)
b.set_ylabel("Correct / 195")
b.legend(frameon=False, ncol=3, loc="upper center", fontsize=9, columnspacing=1)
b.set_title(
    "B    Refresh interval, matched seeds", loc="left", fontsize=10, fontweight="bold"
)
fig.savefig(here / "contrast.pdf", metadata={"CreationDate": None})
