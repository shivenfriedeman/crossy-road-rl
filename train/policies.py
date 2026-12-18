"""Networks for the grid observation (13 channels x 15 rows x 21 columns)."""
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class GridCNN(BaseFeaturesExtractor):
    """3x3 convolutions that keep the grid's size, a last one with stride 2, then a linear layer."""

    def __init__(self, observation_space: spaces.Box, channels=(32, 64, 64), features: int = 256):
        super().__init__(observation_space, features)
        c, h, w = observation_space.shape
        layers, in_c = [], c
        for i, out_c in enumerate(channels):
            stride = 2 if i == len(channels) - 1 else 1
            layers += [nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1), nn.ReLU()]
            in_c = out_c
        self.cnn = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, c, h, w)).shape[1]
        self.linear = nn.Sequential(nn.Linear(n, features), nn.ReLU())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(obs))


def policy_kwargs(network: dict) -> dict:
    """SB3 policy_kwargs for a config's network section: {type: cnn|mlp, ...}."""
    kind = network["type"]
    if kind == "cnn":
        return {"features_extractor_class": GridCNN,
                "features_extractor_kwargs": {"channels": tuple(network["channels"]), "features": network["features"]},
                "net_arch": {"pi": list(network["heads"]), "vf": list(network["heads"])}}
    if kind == "mlp":
        return {"net_arch": {"pi": list(network["hidden"]), "vf": list(network["hidden"])}}
    raise ValueError(f"unknown network type {kind!r}")
