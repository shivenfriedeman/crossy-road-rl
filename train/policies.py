"""Networks for the grid observation (13 channels x 15 rows x 21 columns)."""
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


class GridCNN(BaseFeaturesExtractor):
    """3x3 convolutions that keep the grid's size, a last one with stride 2, then a linear layer.

    half_precision runs these layers in float16, which is much faster on the GPU. The weights, the two
    heads, the loss and the optimizer stay float32. No loss scaling: on this network's real PPO batches,
    float16 gradients were within about 1.5% of float32 ones, and scaling them made no difference."""

    def __init__(self, observation_space: spaces.Box, channels=(32, 64, 64), features: int = 256,
                 half_precision: bool = False):
        super().__init__(observation_space, features)
        self.half_precision = half_precision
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
        if not self.half_precision:
            return self.linear(self.cnn(obs))
        with torch.autocast(obs.device.type, dtype=torch.float16):
            out = self.linear(self.cnn(obs))
        return out.float()


def policy_kwargs(network: dict) -> dict:
    """SB3 policy_kwargs for a config's network section: {type: cnn|mlp, ...}."""
    kind = network["type"]
    if kind == "cnn":
        return {"features_extractor_class": GridCNN,
                "features_extractor_kwargs": {"channels": tuple(network["channels"]), "features": network["features"],
                                              "half_precision": network.get("half_precision", False)},
                "net_arch": {"pi": list(network["heads"]), "vf": list(network["heads"])}}
    if kind == "mlp":
        return {"net_arch": {"pi": list(network["hidden"]), "vf": list(network["hidden"])}}
    raise ValueError(f"unknown network type {kind!r}")
