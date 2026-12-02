import json
import numpy as np
import matplotlib.pyplot as plt

from config import RESULTS_DIR

with open(
    RESULTS_DIR / "results.json"
) as f:

    results = json.load(f)

methods = ["ce", "forward_oracle"]

names = [
    "Plain CE",
    "Oracle Forward"
]

macro = [
    results[m]["validation"]["macro_f1"]
    for m in methods
]

minority = [
    results[m]["validation"]["minority_f1"]
    for m in methods
]

x = np.arange(len(methods))

width = 0.32

fig, ax = plt.subplots(
    figsize=(5, 3.5)
)

bars1 = ax.bar(
    x - width / 2,
    macro,
    width,
    label="Macro-F1"
)

bars2 = ax.bar(
    x + width / 2,
    minority,
    width,
    label="Minority-F1"
)

ax.bar_label(bars1, fmt="%.3f")
ax.bar_label(bars2, fmt="%.3f")

ax.set_xticks(x)
ax.set_xticklabels(names)

ax.set_ylabel("Validation F1")
ax.set_ylim(0, 1.08)

ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

fig.savefig(
    RESULTS_DIR / "comparison.pdf"
)

fig.savefig(
    RESULTS_DIR / "comparison.png",
    dpi=600
)

plt.show()