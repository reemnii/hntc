import copy
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import (
    DataLoader,
    TensorDataset
)

from sklearn.metrics import (
    f1_score,
    accuracy_score
)

from config import *
from model import MLP
from transition import forward_corrected_loss


def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, X, y, minority_classes):

    model.eval()

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=4096,
        shuffle=False
    )

    predictions = []

    with torch.no_grad():

        for (xb,) in loader:

            xb = xb.to(DEVICE)

            logits = model(xb)

            pred = logits.argmax(dim=1)

            predictions.extend(
                pred.cpu().numpy()
            )

    predictions = np.asarray(predictions)

    per_class = f1_score(
        y,
        predictions,
        labels=np.arange(NUM_CLASSES),
        average=None,
        zero_division=0
    )

    return {
        "macro_f1": float(per_class.mean()),
        "minority_f1": float(
            per_class[minority_classes].mean()
        ),
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "per_class_f1": per_class.tolist()
    }


def train_model(
    method,
    X_train,
    y_noisy,
    X_val,
    y_val,
    minority_classes,
    T=None,
    seed=0
):

    set_seed(seed)

    model = MLP(
        X_train.shape[1],
        NUM_CLASSES
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    dataset = TensorDataset(
        torch.tensor(
            X_train,
            dtype=torch.float32
        ),
        torch.tensor(
            y_noisy,
            dtype=torch.long
        )
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    if T is not None:
        T = torch.tensor(
            T,
            dtype=torch.float32,
            device=DEVICE
        )

    best_f1 = -1
    best_state = None
    history = []

    start = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        total_samples = 0

        for xb, yb in loader:

            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()

            logits = model(xb)

            if method == "ce":

                loss = F.cross_entropy(
                    logits, yb
                )

            elif method in [
                "forward_oracle",
                "forward_anchor",
                "hntc",
                "forward_uniform",
                "forward_shuffled"
            ]:

                loss = forward_corrected_loss(
                    logits, yb, T
                )

            else:
                raise ValueError(method)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            total_samples += len(yb)

        metrics = evaluate(
            model,
            X_val,
            y_val,
            minority_classes
        )

        metrics["epoch"] = epoch + 1
        metrics["loss"] = (
            total_loss / total_samples
        )

        history.append(metrics)

        print(
            f"{method} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Macro-F1: "
            f"{metrics['macro_f1']:.4f} | "
            f"Minority-F1: "
            f"{metrics['minority_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_f1:

            best_f1 = metrics["macro_f1"]

            best_state = copy.deepcopy(
                model.state_dict()
            )

    model.load_state_dict(best_state)

    runtime = time.time() - start

    return model, history, runtime