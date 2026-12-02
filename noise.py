import numpy as np


def build_transition_matrix(
    class_to_category,
    eta,
    alpha
):

    K = len(class_to_category)

    I = np.eye(K, dtype=np.float64)

    U = (np.ones((K, K)) - I) / (K - 1)

    S = np.zeros((K, K))

    for i in range(K):

        siblings = [
            j for j in range(K)
            if j != i
            and class_to_category[j]
            == class_to_category[i]
        ]

        if siblings:
            S[i, siblings] = 1.0 / len(siblings)
        else:
            S[i] = U[i]

    T = (1 - eta) * I + eta * (
        alpha * S + (1 - alpha) * U
    )

    assert np.all(T >= 0)
    assert np.allclose(T.sum(axis=1), 1)

    return T


def inject_noise(y_clean, T, seed):

    rng = np.random.default_rng(seed)

    y_noisy = y_clean.copy()

    K = T.shape[0]

    for c in range(K):

        indices = np.where(y_clean == c)[0]

        y_noisy[indices] = rng.choice(
            K,
            size=len(indices),
            p=T[c]
        )

    actual_noise = np.mean(
        y_noisy != y_clean
    )

    print(
        f"Actual corruption: "
        f"{actual_noise:.4f}"
    )

    return y_noisy