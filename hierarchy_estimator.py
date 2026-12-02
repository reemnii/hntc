import numpy as np
from scipy.optimize import minimize

from noise import build_transition_matrix


def fit_hierarchy_matrix(
    T_anchor,
    class_to_category
):

    K = len(class_to_category)

    I = np.eye(K)

    S = build_transition_matrix(
        class_to_category,
        eta=1.0,
        alpha=1.0
    )

    U = build_transition_matrix(
        class_to_category,
        eta=1.0,
        alpha=0.0
    )

    def construct_matrix(params):

        a, b = params

        return (
            (1 - a - b) * I
            + a * S
            + b * U
        )

    def objective(params):

        T = construct_matrix(params)

        return np.mean(
            (T - T_anchor) ** 2
        )

    result = minimize(
        objective,
        x0=np.array([0.1, 0.1]),
        method="SLSQP",
        bounds=[
            (0.0, 1.0),
            (0.0, 1.0)
        ],
        constraints=[
            {
                "type": "ineq",
                "fun": lambda p: 1 - p.sum()
            }
        ],
        options={
            "ftol": 1e-12,
            "maxiter": 1000
        }
    )

    if not result.success:

        raise RuntimeError(
            result.message
        )

    a, b = result.x

    eta_hat = a + b

    alpha_hat = (
        a / eta_hat
        if eta_hat > 1e-8
        else 0.0
    )

    T_hierarchy = construct_matrix(
        result.x
    )

    T_hierarchy = np.maximum(
        T_hierarchy, 0
    )

    T_hierarchy /= T_hierarchy.sum(
        axis=1,
        keepdims=True
    )

    assert np.allclose(
        T_hierarchy.sum(axis=1),
        1
    )

    print("\nHIERARCHY ESTIMATION")

    print(
        f"Estimated noise rate: "
        f"{eta_hat:.4f}"
    )

    print(
        f"Estimated sibling preference: "
        f"{alpha_hat:.4f}"
    )

    print(
        f"Condition number: "
        f"{np.linalg.cond(T_hierarchy):.4f}"
    )

    return (
        T_hierarchy,
        float(eta_hat),
        float(alpha_hat)
    )