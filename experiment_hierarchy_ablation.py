
import json
import numpy as np

from config import BASE_DIR, DATA_PATH
from noise import build_transition_matrix
from hierarchy_estimator import fit_hierarchy_matrix

from contextlib import redirect_stdout
from io import StringIO


SEEDS = [0, 1, 2, 3, 4]
N_SHUFFLES = 100

NOISE_RATE = 0.4
ALPHA = 0.8


def main():

    output_dir = BASE_DIR / "results_hierarchy_ablation"
    output_dir.mkdir(exist_ok=True)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        hierarchy = data["sub2cat"]

    T_true = build_transition_matrix(
        hierarchy,
        NOISE_RATE,
        ALPHA
    )

    results = []

    for seed in SEEDS:

        print(f"\n{'=' * 55}")
        print(f"SEED {seed}")
        print("=" * 55)

        # Seed 0 was saved separately.
        if seed == 0:

            folder = BASE_DIR / "results_estimated"

            T_anchor = np.load(folder / "T_anchor.npy")
            T_hntc = np.load(folder / "T_hntc.npy")

        else:

            folder = (
                BASE_DIR
                / "results_multiseed"
                / f"seed_{seed}"
            )

            T_anchor = np.load(
                folder / "forward_anchor_matrix.npy"
            )

            T_hntc = np.load(
                folder / "hntc_matrix.npy"
            )

            T_oracle = np.load(
                folder / "forward_oracle_matrix.npy"
            )

            assert np.allclose(
                T_oracle, T_true, atol=1e-6
            ), f"Noise matrix mismatch for seed {seed}"

        # Refit the correct hierarchy to verify
        # compatibility with saved matrices.
        with redirect_stdout(StringIO()):

            T_check, _, _ = fit_hierarchy_matrix(
                T_anchor, hierarchy
            )

        assert np.allclose(
            T_check, T_hntc, atol=1e-5
        ), f"Saved HNTC matrix mismatch for seed {seed}"

        anchor_error = float(
            np.linalg.norm(T_anchor - T_true)
        )

        hntc_error = float(
            np.linalg.norm(T_hntc - T_true)
        )

        shuffled_errors = []
        shuffled_alphas = []

        rng = np.random.default_rng(123)

        for i in range(N_SHUFFLES):

            shuffled_hierarchy = rng.permutation(
                hierarchy
            )

            # Suppress repeated estimator output.
            with redirect_stdout(StringIO()):

                T_shuffled, eta_hat, alpha_hat = (
                    fit_hierarchy_matrix(
                        T_anchor,
                        shuffled_hierarchy
                    )
                )

            error = float(
                np.linalg.norm(T_shuffled - T_true)
            )

            shuffled_errors.append(error)
            shuffled_alphas.append(float(alpha_hat))

        shuffled_errors = np.asarray(shuffled_errors)
        shuffled_alphas = np.asarray(shuffled_alphas)

        wins = int(
            np.sum(hntc_error < shuffled_errors)
        )

        empirical_p = (
            1 + np.sum(shuffled_errors <= hntc_error)
        ) / (N_SHUFFLES + 1)

        result = {
            "seed": seed,
            "anchor_error": anchor_error,
            "hntc_error": hntc_error,
            "shuffled_mean_error": float(
                shuffled_errors.mean()
            ),
            "shuffled_std_error": float(
                shuffled_errors.std(ddof=1)
            ),
            "shuffled_min_error": float(
                shuffled_errors.min()
            ),
            "shuffled_max_error": float(
                shuffled_errors.max()
            ),
            "shuffled_mean_alpha": float(
                shuffled_alphas.mean()
            ),
            "hntc_wins": wins,
            "empirical_p": float(empirical_p),
            "shuffled_errors": shuffled_errors.tolist(),
            "shuffled_alphas": shuffled_alphas.tolist()
        }

        results.append(result)

        print(f"Anchor error:         {anchor_error:.6f}")
        print(f"HNTC error:           {hntc_error:.6f}")
        print(
            f"Mean shuffled error:  "
            f"{shuffled_errors.mean():.6f}"
        )
        print(
            f"Best shuffled error:  "
            f"{shuffled_errors.min():.6f}"
        )
        print(
            f"Mean shuffled alpha:  "
            f"{shuffled_alphas.mean():.6f}"
        )
        print(f"HNTC wins:            {wins}/{N_SHUFFLES}")
        print(f"Empirical p:          {empirical_p:.6f}")

        with open(
            output_dir / "results.json", "w"
        ) as f:
            json.dump(results, f, indent=4)

    print("\n" + "=" * 55)
    print("FINAL SUMMARY")
    print("=" * 55)

    mean_hntc = np.mean([
        r["hntc_error"] for r in results
    ])

    mean_shuffled = np.mean([
        r["shuffled_mean_error"] for r in results
    ])

    reduction = (
        1 - mean_hntc / mean_shuffled
    ) * 100

    total_wins = sum([
        r["hntc_wins"] for r in results
    ])

    print(f"Mean HNTC error:     {mean_hntc:.6f}")
    print(f"Mean shuffled error: {mean_shuffled:.6f}")
    print(f"Error reduction:     {reduction:.2f}%")
    print(
        f"Total HNTC wins:      "
        f"{total_wins}/{len(SEEDS) * N_SHUFFLES}"
    )

    print("\nALL ABLATION EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
