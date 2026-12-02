
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

folder = Path("results_multiseed/seed_1")

matrices = {
    "(a) True Matrix": np.load(
        folder / "forward_oracle_matrix.npy"
    ),
    "(b) Anchor Matrix": np.load(
        folder / "forward_anchor_matrix.npy"
    ),
    "(c) Uniform Matrix": np.load(
        folder / "forward_uniform_matrix.npy"
    ),
    "(d) HNTC Matrix": np.load(
        folder / "hntc_matrix.npy"
    )
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9
})

fig, axes = plt.subplots(
    2, 2,
    figsize=(5.5, 5),
    constrained_layout=True
)

for ax, (title, matrix) in zip(
    axes.flat, matrices.items()
):
    im = ax.imshow(
        matrix,
        cmap="Greys",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    ax.set_title(title)
    ax.set_xlabel("Observed class")
    ax.set_ylabel("True class")

    ax.set_xticks([0, 4, 9, 14, 18])
    ax.set_yticks([0, 4, 9, 14, 18])

    ax.set_xticklabels([1, 5, 10, 15, 19])
    ax.set_yticklabels([1, 5, 10, 15, 19])

fig.colorbar(
    im,
    ax=axes,
    shrink=0.8,
    label="Transition probability"
)

plt.savefig(
    "transition_matrices.pdf",
    bbox_inches="tight"
)

plt.savefig(
    "transition_matrices.png",
    dpi=600,
    bbox_inches="tight"
)

plt.show()
