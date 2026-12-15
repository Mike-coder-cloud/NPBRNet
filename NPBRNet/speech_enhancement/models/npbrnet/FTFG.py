import torch
import torch.nn as nn


class FTFG(nn.Module):
    """Causal complex feature-time-frequency gating.

    Frequency gates use only bins from the current frame. Frequency-dependent
    gates use a running time mean, avoiding the future-frame leakage caused by
    utterance-level adaptive pooling.
    """

    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.freq_fc_real = self._gate(channels, mid)
        self.time_fc_real = self._gate(channels, mid)
        self.freq_fc_imag = self._gate(channels, mid)
        self.time_fc_imag = self._gate(channels, mid)
        self.fusion_real = nn.Conv2d(channels, channels, 1)
        self.fusion_imag = nn.Conv2d(channels, channels, 1)

    @staticmethod
    def _gate(channels, hidden):
        return nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _causal_mean(x):
        count = torch.arange(
            1, x.size(-1) + 1, device=x.device, dtype=x.dtype
        ).view(1, 1, 1, -1)
        return x.cumsum(dim=-1) / count

    def forward(self, x):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected [B, C, F, T, 2]")
        real, imag = x[..., 0], x[..., 1]

        # [B,C,1,T]: current-frame frequency summary.
        freq_real = self.freq_fc_real(real.mean(dim=2, keepdim=True))
        freq_imag = self.freq_fc_imag(imag.mean(dim=2, keepdim=True))
        # [B,C,F,T]: running temporal context at every frequency.
        time_real = self.time_fc_real(self._causal_mean(real))
        time_imag = self.time_fc_imag(self._causal_mean(imag))

        real_out = self.fusion_real(real * freq_real * time_real) + real
        imag_out = self.fusion_imag(imag * freq_imag * time_imag) + imag
        return torch.stack([real_out, imag_out], dim=-1)
