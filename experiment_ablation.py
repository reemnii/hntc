import json
import numpy as np
import torch

from config import *
from data import load_data

from noise import (
    build_transition_matrix,
    inject_noise
)

from ablation import (
    fit_uniform_matrix,
    fit_shuffled_matrix
)

from train import train_model, evaluate


def main():

    output_dir = BASE_DIR / "results_ablation"

    output_dir.mkdir(exist_ok=True)

    previous_dir = BASE_DIR / "results_estimated"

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

    # Reproduce the original experiment.

    T_true = build_transition_matrix(
        hierarchy,
        NOISE_RATE,
        ALPHA
    )

    y_noisy = inject_noise(
        y_train,
        T_true,
        SEED
    )

    # Verify that we use identical noisy labels.

    saved_labels = np.load(
        previous_dir / "noisy_labels.npy"
    )

    assert np.array_equal(
        saved_labels,
        y_noisy
    ), "Noisy labels do not match."

    # Reuse the existing estimated matrices.

    T_anchor = np.load(
        previous_dir / "T_anchor.npy"
    )

    T_hntc = np.load(
        previous_dir / "T_hntc.npy"
    )

    T_uniform, eta_uniform = (
        fit_uniform_matrix(T_anchor)
    )

    (
        T_shuffled,
        eta_shuffled,
        alpha_shuffled,
        shuffled_hierarchy
    ) = fit_shuffled_matrix(
        T_anchor,
        hierarchy,
        shuffle_seed=123
    )

    matrices = {
        "forward_uniform": T_uniform,
        "forward_shuffled": T_shuffled
    }

    diagnostics = {}

    print("\nMATRIX ERROR COMPARISON")

    all_matrices = {
        "anchor": T_anchor,
        "hntc": T_hntc,
        **matrices
    }

    for method, T in all_matrices.items():

        error = float(
            np.linalg.norm(T - T_true)
        )

        condition = float(
            np.linalg.cond(T)
        )

        diagnostics[method] = {
            "matrix_error": error,
            "condition_number": condition
        }

        print(
            f"{method}: "
            f"error={error:.6f}, "
            f"condition={condition:.4f}"
        )

    diagnostics["parameters"] = {
        "eta_uniform": eta_uniform,
        "eta_shuffled": eta_shuffled,
        "alpha_shuffled": alpha_shuffled,
        "shuffled_hierarchy":
            shuffled_hierarchy.tolist()
    }

    with open(
        output_dir / "diagnostics.json",
        "w"
    ) as f:

        json.dump(
            diagnostics,
            f,
            indent=4
        )

    results = {}

    for method, T in matrices.items():

        print(f"\nTRAINING {method}")

        np.save(
            output_dir / f"{method}_matrix.npy",
            T
        )

        model, history, runtime = train_model(
            method=method,
            X_train=X_train,
            y_noisy=y_noisy,
            X_val=X_val,
            y_val=y_val,
            minority_classes=minority_classes,
            T=T,
            seed=SEED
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
            output_dir / f"{method}.pt"
        )

        with open(
            output_dir / "results.json",
            "w"
        ) as f:

            json.dump(
                results,
                f,
                indent=4
            )

    print("\nFINAL ABLATION RESULTS")

    for method, result in results.items():

        print(
            method,
            result["validation"]
        )


if __name__ == "__main__":
    main()