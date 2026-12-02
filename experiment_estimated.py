import json
import numpy as np
import torch

from config import *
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

from train import train_model, evaluate


def main():

    output_dir = BASE_DIR / "results_estimated"
    output_dir.mkdir(exist_ok=True)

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

        subtype_names = data["subtype_names"]

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    minority_classes = np.argsort(
        counts
    )[:5]

    # Reproduce the original synthetic corruption.
    # This belongs to the experimental simulator,
    # not the proposed estimator.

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

    cache = output_dir / "oof_probabilities.npy"
    label_cache = output_dir / "noisy_labels.npy"

    if cache.exists() and label_cache.exists():

        saved_labels = np.load(label_cache)

        if not np.array_equal(
            saved_labels, y_noisy
        ):
            raise ValueError(
                "Cached labels do not match."
            )

        print("Loading cached OOF predictions")

        probabilities = np.load(cache)

        assert probabilities.shape == (
            len(X_train),
            NUM_CLASSES
        )

    else:

        probabilities = estimate_oof_probabilities(
            X_train,
            y_noisy,
            seed=SEED,
            n_splits=2,
            epochs=10
        )

        np.save(cache, probabilities)

        np.save(label_cache, y_noisy)

    print("\nEstimating unrestricted matrix")

    T_anchor = estimate_anchor_matrix(
        probabilities
    )

    T_hntc, eta_hat, alpha_hat = (
        fit_hierarchy_matrix(
            T_anchor,
            hierarchy
        )
    )

    np.save(
        output_dir / "T_anchor.npy",
        T_anchor
    )

    np.save(
        output_dir / "T_hntc.npy",
        T_hntc
    )

    # Ground-truth matrix is used only for
    # diagnostic evaluation, not estimation.

    anchor_error = np.linalg.norm(
        T_anchor - T_true
    )

    hntc_error = np.linalg.norm(
        T_hntc - T_true
    )

    print("\nMATRIX DIAGNOSTICS")

    print("Anchor error:", anchor_error)

    print("HNTC error:", hntc_error)

    diagnostics = {
        "estimated_eta": eta_hat,
        "estimated_alpha": alpha_hat,
        "anchor_error": float(anchor_error),
        "hntc_error": float(hntc_error),
        "anchor_condition": float(
            np.linalg.cond(T_anchor)
        ),
        "hntc_condition": float(
            np.linalg.cond(T_hntc)
        )
    }

    with open(
        output_dir / "estimation.json",
        "w"
    ) as f:

        json.dump(
            diagnostics, f, indent=4
        )

    results = {}

    matrices = {
        "forward_anchor": T_anchor,
        "hntc": T_hntc
    }

    for method, T in matrices.items():

        print(f"\nTRAINING {method}")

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
                results, f, indent=4
            )

    print("\nFINAL VALIDATION RESULTS")

    for method, result in results.items():

        print(
            method,
            result["validation"]
        )


if __name__ == "__main__":
    main()