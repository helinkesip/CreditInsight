from torch import nn


class MLP(nn.Sequential):
    def __init__(self, dropout: float = 0.0, use_batch_norm: bool = False) -> None:
        layers = []
        for inputs, outputs in ((59, 64), (64, 32)):
            layers.append(nn.Linear(inputs, outputs))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(outputs))
            layers.append(nn.ReLU())
            if dropout != 0:
                layers.append(nn.Dropout(dropout))
        super().__init__(*layers, nn.Linear(32, 3))
