from torch import nn


class MLP(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            nn.Linear(59, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3),
        )
