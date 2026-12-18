"""The model: 3 conv blocks, flatten per 40 ms slice, 2 hidden layers, 3 heads.

    [B, 1, frames, 40]
      conv 32  + ReLU + pool (2,2)  -> 20 ms per column, 20 rows
      conv 64  + ReLU + pool (2,2)  -> 40 ms per column, 10 rows
      conv 128 + ReLU + pool (1,2)  -> 40 ms per column,  5 rows
      flatten each slice            -> 640 numbers per slice
      hidden 1: 256, looks at 5 neighbouring slices
      hidden 2: 256, looks at 5 slices, 2 apart
      heads: consonant 31, vowel 7, joint 38 (each its own softmax)
"""

import torch
import torch.nn as nn

from .labels import HEADS


def conv_block(in_maps: int, out_maps: int, pool: tuple[int, int]) -> nn.Module:
    """Generic conv layer: 3x3 filters + ReLU + max pool. pool = (time, frequency)."""
    return nn.Sequential(
        nn.Conv2d(in_maps, out_maps, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(pool),
    )


def flatten_per_slice(x: torch.Tensor) -> torch.Tensor:
    """[B, maps, slices, freq] -> [B, maps * freq, slices].
    Each 40 ms slice becomes one column of 128 x 5 = 640 numbers."""
    b, maps, slices, freq = x.shape
    return x.permute(0, 1, 3, 2).reshape(b, maps * freq, slices)


def slice_network(n_input: int, hidden: list[int], outputs: dict[str, int],
                  kernel: int = 5, dropout: float = 0.2) -> nn.ModuleDict:
    """Generic network run on every slice.
    Hidden layers look at `kernel` neighbouring slices; the spacing doubles each layer.
    One output head per name, each a dense layer on the slice's own values."""
    layers, size, dilation = [], n_input, 1
    for h in hidden:
        layers += [nn.Conv1d(size, h, kernel_size=kernel, padding=(kernel // 2) * dilation,
                             dilation=dilation),
                   nn.ReLU(), nn.Dropout(dropout)]
        size, dilation = h, dilation * 2
    heads = {name: nn.Conv1d(size, n, kernel_size=1) for name, n in outputs.items()}
    return nn.ModuleDict({"hidden": nn.Sequential(*layers), **heads})


class SoundModel(nn.Module):
    def __init__(self, n_mels: int = 40):
        super().__init__()
        self.convs = nn.Sequential(
            conv_block(1, 32, pool=(2, 2)),
            conv_block(32, 64, pool=(2, 2)),
            conv_block(64, 128, pool=(1, 2)),
        )
        self.net = slice_network(128 * (n_mels // 8), hidden=[256, 256],
                                 outputs={name: len(alphabet) for name, alphabet in HEADS.items()})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """x: [B, 1, frames, 40] -> {head: log-probabilities [B, slices, classes]}"""
        x = self.convs(x)                          # [B, 128, slices, 5]
        x = flatten_per_slice(x)                   # [B, 640, slices]
        x = self.net["hidden"](x)                  # [B, 256, slices]
        return {name: self.net[name](x).permute(0, 2, 1).log_softmax(-1) for name in HEADS}
