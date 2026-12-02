import numpy as np

from noise import build_transition_matrix
from hierarchy_estimator import fit_hierarchy_matrix


def fit_uniform_matrix(T_anchor):

    K = T_anchor.shape[0]

    I = np.eye(K)

    U = (np.ones((K, K)) - I) / (K - 1)

    D = U - I

    eta_hat = np.sum(
        (T_anchor - I) * D
    ) / np.sum(D ** 2)

    eta_hat = float(
        np.clip(eta_hat, 0.0, 1.0)
    )

    T_uniform = (
        (1 - eta_hat) * I
        + eta_hat * U
    )

    assert np.allclose(
        T_uniform.sum(axis=1), 1
    )

    print("\nUNIFORM ESTIMATION")

    print(
        f"Estimated noise rate: "
        f"{eta_hat:.4f}"
    )

    return T_uniform, eta_hat


def fit_shuffled_matrix(
    T_anchor,
    hierarchy,
    shuffle_seed=123
):

    rng = np.random.default_rng(
        shuffle_seed
    )

    shuffled_hierarchy = rng.permutation(
        hierarchy
    )

    print("\nSHUFFLED HIERARCHY")

    print("Original:", hierarchy)
    print("Shuffled:", shuffled_hierarchy)

    T_shuffled, eta_hat, alpha_hat = (
        fit_hierarchy_matrix(
            T_anchor,
            shuffled_hierarchy
        )
    )

    return (
        T_shuffled,
        eta_hat,
        alpha_hat,
        shuffled_hierarchy
    )