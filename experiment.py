import json
import numpy as np
import torch

from config import *
from data import load_data

from noise import (
    build_transition_matrix,
    inject_noise
)

from train import train_model, evaluate


def main():

    print("Device:", DEVICE)

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = load_data()

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    with np.load(DATA_PATH, allow_pickle=False) as data:
        class_to_category = data["sub2cat"]
        subtype_names = data["subtype_names"]
        category_names = data["category_names"]

    print("\nAttack hierarchy:")
    for i, name in enumerate(subtype_names):
        category = category_names[class_to_category[i]]
        print(f"{i}: {name} -> {category}")

    assert len(class_to_category) == NUM_CLASSES

    assert np.array_equal(
        np.unique(y_train),
        np.arange(NUM_CLASSES)
    )

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES
    )

    minority_classes = np.argsort(counts)[:5]

    print("\nFive rarest subtypes:")
    for c in minority_classes:
        print(f"{subtype_names[c]}: {counts[c]} samples")

    T = build_transition_matrix(
        class_to_category,
        NOISE_RATE,
        ALPHA
    )

    print("\nTransition matrix checks:")
    print("Shape:", T.shape)
    print("Rows sum to one:", np.allclose(T.sum(axis=1), 1))
    print("Diagonal probabilities:", np.diag(T))
    print("Matrix condition number:", np.linalg.cond(T))

    print("\nExample: DDoS-UDP corruption")
    for j in range(NUM_CLASSES):
        print(f"{subtype_names[j]}: {T[14, j]:.4f}")

    np.save(
        RESULTS_DIR / "transition_matrix.npy",
        T
    )

    y_noisy = inject_noise(
        y_train,
        T,
        SEED
    )

    results = {}

    for method in [
        "ce",
        "forward_oracle"
    ]:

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

        val_metrics = evaluate(
            model,
            X_val,
            y_val,
            minority_classes
        )

        results[method] = {
            "validation": val_metrics,
            "runtime_seconds": runtime,
            "history": history
        }

        torch.save(
            model.state_dict(),
            RESULTS_DIR / f"{method}.pt"
        )

        with open(
            RESULTS_DIR / "results.json",
            "w"
        ) as f:

            json.dump(
                results,
                f,
                indent=4
            )

    print("\nFINAL VALIDATION RESULTS")

    for method, result in results.items():

        print(
            method,
            result["validation"]
        )


if __name__ == "__main__":
    main()
