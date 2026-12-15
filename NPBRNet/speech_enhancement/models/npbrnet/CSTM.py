import torch
import torch.nn.functional as F
from torch import nn


class CSTM(nn.Module):
    """Frame-wise complex spectral-channel attention.

    CSTM models frequency and channel relationships inside the current STFT
    frame. It contains no temporal convolution; causal temporal modeling is
    deliberately left to the encoder and SCCM.
    """

    def __init__(self, channels, factor=8):
        super().__init__()
        self.groups = factor
        if channels % self.groups != 0:
            raise ValueError("channels must be divisible by factor")
        group_channels = channels // self.groups
        self.conv1x1_r = nn.Conv2d(group_channels, group_channels, 1)
        self.conv1x1_i = nn.Conv2d(group_channels, group_channels, 1)
        self.conv3x3_r = nn.Conv2d(
            group_channels, group_channels, kernel_size=(3, 1), padding=0
        )
        self.conv3x3_i = nn.Conv2d(
            group_channels, group_channels, kernel_size=(3, 1), padding=0
        )
        self.residual_logit = nn.Parameter(torch.tensor(-2.0))

    @staticmethod
    def _channel_norm(x, eps=1e-5):
        mean = x.mean(dim=1, keepdim=True)
        variance = (x - mean).square().mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + eps)

    def forward(self, x):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected [B, C, F, T, 2]")
        batch, channels, freqs, frames, _ = x.shape
        group_channels = channels // self.groups
        real = x[..., 0].reshape(batch * self.groups, group_channels, freqs, frames)
        imag = x[..., 1].reshape(batch * self.groups, group_channels, freqs, frames)

        # All summaries are calculated independently at each time frame.
        context_r = real + real.mean(dim=2, keepdim=True)
        context_i = imag + imag.mean(dim=2, keepdim=True)
        gate_r = torch.sigmoid(
            self.conv1x1_r(context_r) - self.conv1x1_i(context_i)
        )
        gate_i = torch.sigmoid(
            self.conv1x1_r(context_i) + self.conv1x1_i(context_r)
        )
        attended_r = self._channel_norm(real * gate_r)
        attended_i = self._channel_norm(imag * gate_i)

        # Symmetric frequency padding only; the time axis is untouched.
        local_padding = (0, 0, 1, 1)
        local_r = self.conv3x3_r(F.pad(real, local_padding))
        local_i = self.conv3x3_i(F.pad(imag, local_padding))

        channel_attended_r = torch.softmax(
            attended_r.mean(dim=2, keepdim=True), dim=1
        )
        channel_local_r = torch.softmax(
            local_r.mean(dim=2, keepdim=True), dim=1
        )
        channel_attended_i = torch.softmax(
            attended_i.mean(dim=2, keepdim=True), dim=1
        )
        channel_local_i = torch.softmax(
            local_i.mean(dim=2, keepdim=True), dim=1
        )
        weight_r = (
            channel_attended_r * local_r + channel_local_r * attended_r
        ).sum(dim=1, keepdim=True)
        weight_i = (
            channel_attended_i * local_i + channel_local_i * attended_i
        ).sum(dim=1, keepdim=True)

        # Attention proposal followed by a learnable residual skip.
        output_r = (real * (0.5 + weight_r.sigmoid())).reshape(
            batch, channels, freqs, frames
        )
        output_i = (imag * (0.5 + weight_i.sigmoid())).reshape(
            batch, channels, freqs, frames
        )
        attended = torch.stack([output_r, output_i], dim=-1)
        return x + torch.sigmoid(self.residual_logit) * (attended - x)
