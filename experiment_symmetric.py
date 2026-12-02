
import json
import numpy as np
import torch

from config import *
# Symmetric noise experimental settings
NOISE_RATE = 0.2
ALPHA = 0.0

from data import load_data

from noise import (
    build_transition_matrix,
    inject_noise
)

from estimate_transition import (
    estimate_oof_probabilities,
    estimate_anchor_matrix
)

from hierarchy_estimator import (
    fit_hierarchy_matrix
)

from ablation import fit_uniform_matrix
from train import train_model, evaluate


SEEDS = [0, 1, 2, 3, 4]

METHODS = [
    "ce",
    "forward_anchor",
    "forward_uniform",
    "hntc",
    "forward_oracle"
]


def save_json(path, data):

    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w") as f:
        json.dump(data, f, indent=4)

    temporary_path.replace(path)


def main():

    root = BASE_DIR / f"results_symmetric_{int(NOISE_RATE * 100)}"
    root.mkdir(exist_ok=True)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = load_data()

    with np.load(
        DATA_PATH,
        allow_pickle=False
    ) as data:

        hierarchy = data["sub2cat"]

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    minority_classes = np.argsort(
        counts
    )[:5]

    T_true = build_transition_matrix(
        hierarchy,
        NOISE_RATE,
        ALPHA
    )

    for seed in SEEDS:

        print("\n" + "=" * 60)
        print(f"STARTING SEED {seed}")
        print("=" * 60)

        output_dir = root / f"seed_{seed}"
        output_dir.mkdir(exist_ok=True)

        results_path = output_dir / "results.json"

        if results_path.exists():

            with open(results_path) as f:
                results = json.load(f)

        else:
            results = {}

        if all(
            method in results
            and (output_dir / f"{method}.pt").exists()
            for method in METHODS
        ):

            print("Seed already completed.")
            continue

        y_noisy = inject_noise(
            y_train,
            T_true,
            seed
        )

        probability_path = (
            output_dir / "oof_probabilities.npy"
        )

        label_path = (
            output_dir / "noisy_labels.npy"
        )

        if (
            probability_path.exists()
            and label_path.exists()
        ):

            saved_labels = np.load(label_path)

            assert np.array_equal(
                saved_labels,
                y_noisy
            ), "Cached labels do not match."

            probabilities = np.load(
                probability_path
            )

            assert probabilities.shape == (
                len(y_noisy),
                NUM_CLASSES
            )

            print("Loaded cached OOF predictions.")

        else:

            probabilities = (
                estimate_oof_probabilities(
                    X_train,
                    y_noisy,
                    seed=seed,
                    n_splits=2,
                    epochs=10
                )
            )

            np.save(
                probability_path,
                probabilities
            )

            np.save(
                label_path,
                y_noisy
            )

        T_anchor = estimate_anchor_matrix(
            probabilities
        )

        T_hntc, eta_hat, alpha_hat = (
            fit_hierarchy_matrix(
                T_anchor,
                hierarchy
            )
        )

        T_uniform, eta_uniform = (
            fit_uniform_matrix(T_anchor)
        )

        matrices = {
            "ce": None,
            "forward_anchor": T_anchor,
            "forward_uniform": T_uniform,
            "hntc": T_hntc,
            "forward_oracle": T_true
        }

        diagnostics = {
            "seed": seed,
            "true_eta": NOISE_RATE,
            "true_alpha": ALPHA,
            "estimated_eta": eta_hat,
            "estimated_alpha": alpha_hat,
            "eta_uniform": eta_uniform,
            "actual_corruption": float(
                np.mean(y_noisy != y_train)
            )
        }

        for method, T in matrices.items():

            if T is None:
                continue

            diagnostics[method] = {
                "matrix_error": float(
                    np.linalg.norm(T - T_true)
                ),
                "condition_number": float(
                    np.linalg.cond(T)
                )
            }

            np.save(
                output_dir / f"{method}_matrix.npy",
                T
            )

        save_json(
            output_dir / "diagnostics.json",
            diagnostics
        )

        print("\nMATRIX DIAGNOSTICS")

        print(
            json.dumps(
                diagnostics,
                indent=4
            )
        )

        for method in METHODS:

            model_path = (
                output_dir / f"{method}.pt"
            )

            if (
                method in results
                and model_path.exists()
            ):

                print(f"Skipping {method}: completed.")
                continue

            print(
                f"\nSEED {seed} | TRAINING {method}"
            )

            model, history, runtime = train_model(
                method=method,
                X_train=X_train,
                y_noisy=y_noisy,
                X_val=X_val,
                y_val=y_val,
                minority_classes=minority_classes,
                T=matrices[method],
                seed=seed
            )

            metrics = evaluate(
                model,
                X_val,
                y_val,
                minority_classes
            )

            results[method] = {
                "validation": metrics,
                "runtime_seconds": runtime,
                "history": history
            }

            torch.save(
                model.state_dict(),
                model_path
            )

            save_json(
                results_path,
                results
            )

            print(
                f"\nCOMPLETED SEED {seed} "
                f"| {method}"
            )

            print(
                f"Macro-F1: "
                f"{metrics['macro_f1']:.4f}"
            )

            print(
                f"Minority-F1: "
                f"{metrics['minority_f1']:.4f}"
            )

        print(f"\nSEED {seed} COMPLETED")

    print("\nALL EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
