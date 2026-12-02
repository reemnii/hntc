import numpy as np
import torch
import torch.nn.functional as F

from sklearn.model_selection import StratifiedKFold

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from config import (
    DEVICE,
    NUM_CLASSES,
    BATCH_SIZE,
    LEARNING_RATE
)

from model import MLP
from train import set_seed


def estimate_oof_probabilities(
    X,
    y_noisy,
    seed=0,
    n_splits=2,
    epochs=10
):

    probabilities = np.zeros(
        (len(X), NUM_CLASSES),
        dtype=np.float32
    )

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    for fold, (train_idx, hold_idx) in enumerate(
        splitter.split(X, y_noisy)
    ):

        print(
            f"\nEstimator fold "
            f"{fold + 1}/{n_splits}"
        )

        set_seed(seed + fold)

        model = MLP(
            X.shape[1],
            NUM_CLASSES
        ).to(DEVICE)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        dataset = TensorDataset(
            torch.from_numpy(X[train_idx]),
            torch.from_numpy(y_noisy[train_idx])
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        for epoch in range(epochs):

            model.train()
            total_loss = 0

            for xb, yb in loader:

                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)

                optimizer.zero_grad()

                logits = model(xb)

                loss = F.cross_entropy(
                    logits, yb
                )

                loss.backward()
                optimizer.step()

                total_loss += (
                    loss.item() * len(yb)
                )

            print(
                f"Fold {fold + 1} | "
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: "
                f"{total_loss / len(dataset):.4f}"
            )

        model.eval()

        hold_loader = DataLoader(
            TensorDataset(
                torch.from_numpy(X[hold_idx])
            ),
            batch_size=4096,
            shuffle=False
        )

        fold_predictions = []

        with torch.no_grad():

            for (xb,) in hold_loader:

                logits = model(xb.to(DEVICE))

                probs = F.softmax(
                    logits, dim=1
                )

                fold_predictions.append(
                    probs.cpu().numpy()
                )

        probabilities[hold_idx] = np.concatenate(
            fold_predictions,
            axis=0
        )

    assert np.allclose(
        probabilities.sum(axis=1),
        1,
        atol=1e-5
    )

    return probabilities


def estimate_anchor_matrix(
    probabilities,
    anchor_fraction=0.001,
    min_anchors=30
):

    K = probabilities.shape[1]

    T = np.zeros((K, K))

    n_anchors = max(
        min_anchors,
        int(len(probabilities) * anchor_fraction)
    )

    n_anchors = min(
        n_anchors,
        len(probabilities)
    )

    for c in range(K):

        indices = np.argsort(
            probabilities[:, c]
        )[-n_anchors:]

        T[c] = probabilities[indices].mean(
            axis=0
        )

        print(
            f"Class {c:02d} | "
            f"Anchors: {len(indices)} | "
            f"Estimated diagonal: {T[c,c]:.4f}"
        )

    T = np.maximum(T, 1e-8)

    T /= T.sum(axis=1, keepdims=True)

    return T