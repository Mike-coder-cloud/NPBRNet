import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalNoiseEstimator(nn.Module):
    """Estimate a soft noise posterior from a complex feature map.

    Input:  [B, C, F, T, 2]
    Output: [B, 1, F, T]
    """

    def __init__(self, hidden_channels=12, temporal_kernel=3):
        super().__init__()
        if temporal_kernel < 1:
            raise ValueError("temporal_kernel must be positive")
        self.temporal_kernel = temporal_kernel
        self.in_proj = nn.Conv2d(1, hidden_channels, kernel_size=1)
        self.depthwise = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=(5, temporal_kernel),
            groups=hidden_channels,
            bias=False,
        )
        self.out_proj = nn.Conv2d(hidden_channels, 1, kernel_size=1)
        self.act = nn.PReLU(hidden_channels)

        # Start from an uninformative posterior. The enhancement loss can then
        # learn the routing without perturbing the baseline too aggressively.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected a complex feature map [B, C, F, T, 2]")

        magnitude = torch.sqrt(x[..., 0].square() + x[..., 1].square() + 1e-8)
        log_magnitude = torch.log1p(magnitude.mean(dim=1, keepdim=True))

        # Per-frame frequency normalization is causal and gives identical
        # results for whole-utterance and chunked inference. Utterance-level
        # statistics would leak future frames into the noise posterior.
        mean = log_magnitude.mean(dim=2, keepdim=True)
        std = log_magnitude.std(dim=2, keepdim=True, unbiased=False)
        features = (log_magnitude - mean) / (std + 1e-5)

        features = self.in_proj(features)
        # F.pad order is (time-left, time-right, freq-top, freq-bottom).
        features = F.pad(features, (self.temporal_kernel - 1, 0, 2, 2))
        features = self.act(self.depthwise(features))
        return torch.sigmoid(self.out_proj(features))
