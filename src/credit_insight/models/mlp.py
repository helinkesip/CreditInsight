from torch import nn


class MLP(nn.Sequential):
    def __init__(self, dropout: float = 0.0) -> None:
        layers = []
        for inputs, outputs in ((59, 128), (128, 64)):
            layers.extend([nn.Linear(inputs, outputs), nn.ReLU()])
            if dropout != 0:
                layers.append(nn.Dropout(dropout))
        super().__init__(*layers, nn.Linear(64, 3))
