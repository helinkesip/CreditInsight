import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


ACTIVATIONS = {
    "ReLU": nn.ReLU,
    "LeakyReLU": partial(nn.LeakyReLU, negative_slope=0.01),
    "GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "Tanh": nn.Tanh,
}


class MultiTaskHead(nn.Module):
    def __init__(self, input_dim: int = 32) -> None:
        super().__init__()
        self.multiclass = nn.Linear(input_dim, 3)
        with torch.random.fork_rng(devices=[]):
            self.score = nn.Linear(input_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.multiclass(x), self.score(x)


class MLP(nn.Sequential):
    GAP_EPSILON = 1e-6

    def __init__(
        self,
        dropout: float = 0.0,
        use_batch_norm: bool = False,
        use_ordinal: bool = False,
        initial_thresholds: tuple[float, float] | None = None,
        use_coral: bool = False,
        use_multitask: bool = False,
        input_dim: int = 59,
        hidden_dims: tuple[int, ...] = (64, 32),
        activation: str = "ReLU",
    ) -> None:
        if activation not in ACTIVATIONS:
            raise ValueError(f"Geçersiz aktivasyon: {activation}")
        layers = []
        for outputs in hidden_dims:
            layers.append(nn.Linear(input_dim, outputs))
            input_dim = outputs
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(outputs))
            layers.append(ACTIVATIONS[activation]())
            if dropout != 0:
                layers.append(nn.Dropout(dropout))
        use_ordinal = use_ordinal or use_coral
        if use_multitask:
            output = MultiTaskHead(input_dim)
        else:
            output = nn.Linear(input_dim, 1, bias=False) if use_ordinal else nn.Linear(input_dim, 3)
        super().__init__(*layers, output)
        self.use_multitask = use_multitask
        self.use_ordinal = use_ordinal
        self.use_coral = use_coral
        if use_ordinal or use_multitask:
            theta1, raw_gap = -0.5, 0.0
            if initial_thresholds is not None:
                theta1, theta2 = initial_thresholds
                gap = theta2 - theta1 - self.GAP_EPSILON
                if not math.isfinite(gap) or gap <= 0:
                    raise ValueError("Başlangıç eşik farkı sonlu ve epsilon'dan büyük olmalıdır.")
                raw_gap = gap + math.log(-math.expm1(-gap))
            self.theta1 = nn.Parameter(torch.tensor(float(theta1)))
            self.raw_gap = nn.Parameter(torch.tensor(raw_gap))

    @property
    def gap(self) -> torch.Tensor:
        return F.softplus(self.raw_gap) + self.GAP_EPSILON

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = super().forward(x)
        if self.use_multitask:
            multiclass, output = output
        elif not self.use_ordinal:
            return output
        gap = self.gap
        lower = self.theta1 - output
        upper = lower + gap
        if self.use_multitask:
            return torch.cat((multiclass, -lower, -upper), dim=1)
        if self.use_coral:
            return torch.cat((-lower, -upper), dim=1)
        middle = F.logsigmoid(upper) + F.logsigmoid(-lower) + torch.log(-torch.expm1(-gap))
        return torch.cat((F.logsigmoid(lower), middle, F.logsigmoid(-upper)), dim=1)

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        if self.use_multitask:
            return logits[:, :3].softmax(dim=1)
        if self.use_coral:
            q1, q2 = logits.sigmoid().unbind(dim=1)
            return torch.stack((1 - q1, q1 - q2, q2), dim=1)
        return logits.exp() if self.use_ordinal else logits.softmax(dim=1)
