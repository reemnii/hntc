import torch.nn as nn

from config import (
    HIDDEN_1,
    HIDDEN_2,
    DROPOUT
)


class MLP(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_1, HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),

            nn.Linear(HIDDEN_2, num_classes)
        )

    def forward(self, x):

        return self.network(x)