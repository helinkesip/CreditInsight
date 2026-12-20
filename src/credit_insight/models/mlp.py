import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Sequential):
    def __init__(
        self, dropout: float = 0.0, use_batch_norm: bool = False, use_ordinal: bool = False
    ) -> None:
        layers = []
        for inputs, outputs in ((59, 64), (64, 32)):
            layers.append(nn.Linear(inputs, outputs))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(outputs))
            layers.append(nn.ReLU())
            if dropout != 0:
                layers.append(nn.Dropout(dropout))
        output = nn.Linear(32, 1, bias=False) if use_ordinal else nn.Linear(32, 3)
        super().__init__(*layers, output)
        self.use_ordinal = use_ordinal
        if use_ordinal:
            self.theta1 = nn.Parameter(torch.tensor(-0.5))
            self.raw_gap = nn.Parameter(torch.tensor(0.0))

    @property
    def gap(self) -> torch.Tensor:
        return F.softplus(self.raw_gap) + 1e-6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        if not self.use_ordinal:
            return output
        gap = self.gap
        lower = self.theta1 - output
        upper = lower + gap
        middle = F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-gap))
        return torch.cat((F.logsigmoid(lower), middle, F.logsigmoid(-upper)), dim=1)
