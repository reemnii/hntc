import torch
import torch.nn.functional as F


def forward_corrected_loss(
    logits,
    labels,
    T
):

    p_clean = F.softmax(logits, dim=1)

    p_noisy = p_clean @ T

    p_noisy = p_noisy.clamp(min=1e-8)

    return F.nll_loss(
        torch.log(p_noisy),
        labels
    )


def test_forward_loss():

    torch.manual_seed(0)

    logits = torch.randn(32, 19)

    labels = torch.randint(
        0, 19, (32,)
    )

    T = torch.eye(19)

    ce = F.cross_entropy(logits, labels)

    corrected = forward_corrected_loss(
        logits,
        labels,
        T
    )

    assert torch.allclose(
        ce,
        corrected,
        atol=1e-6
    )

    print("Forward loss test passed.")


if __name__ == "__main__":
    test_forward_loss()