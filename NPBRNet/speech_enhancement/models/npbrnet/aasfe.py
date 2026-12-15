"""Adaptive Auditory Spectral Front-End (AASFE).

AASFE is a causal STFT front-end.  It keeps the low-frequency linear FFT
bins unchanged and maps the less resolution-sensitive high-frequency region
to an ERB grid.  A tiny frame-wise energy controller then applies a positive
gain to every compressed high-frequency band.  The same gain is applied to
the real and imaginary components, so the operation does not rotate phase.
"""

import torch
import torch.nn as nn

try:
    from .auditory_noise_analyzer import PerceptualFrequencyCompressor
except ImportError:
    from auditory_noise_analyzer import PerceptualFrequencyCompressor


class AASFE(PerceptualFrequencyCompressor):
    """Causal, phase-preserving adaptive auditory spectrum encoder.

    Args:
        sample_rate: Audio sample rate in Hz.
        fft_len: FFT length used by the STFT.
        cutoff_hz: Bins at or below this frequency keep their linear
            resolution and are never adaptively scaled.
        high_erb_bands: Number of ERB bands used above ``cutoff_hz``.
        hidden_channels: Width of the lightweight energy controller.
        max_log_gain: Bounds the adaptive high-band gain to
            ``[exp(-max_log_gain), exp(max_log_gain)]``.

    Input/Output:
        ``analysis`` accepts ``[B, C, F, T, 2]`` and returns
        ``[B, C, K, T, 2]``, where
        ``K = low_bins + high_erb_bands``.

    The controller only convolves along frequency (temporal kernel is one),
    making full-utterance and frame-wise streaming analysis equivalent.
    """

    def __init__(
        self,
        sample_rate=16000,
        fft_len=640,
        cutoff_hz=1500.0,
        high_erb_bands=32,
        hidden_channels=8,
        max_log_gain=0.35,
    ):
        super().__init__(
            sample_rate=sample_rate,
            fft_len=fft_len,
            cutoff_hz=cutoff_hz,
            high_erb_bands=high_erb_bands,
        )
        if hidden_channels < 1:
            raise ValueError("hidden_channels must be positive")
        if max_log_gain < 0.0:
            raise ValueError("max_log_gain must be non-negative")

        self.max_log_gain = float(max_log_gain)
        self.energy_controller = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.PReLU(hidden_channels),
            nn.Conv2d(hidden_channels, 1, kernel_size=1),
        )

        # Identity initialization makes AASFE start as the fixed asymmetric
        # auditory compressor.  Training can then introduce adaptive gains
        # without perturbing an existing enhancement backbone at step zero.
        nn.init.zeros_(self.energy_controller[-1].weight)
        nn.init.zeros_(self.energy_controller[-1].bias)
        self.last_high_band_gain = None

    def _high_band_gain(self, high_complex):
        power = high_complex[..., 0].square() + high_complex[..., 1].square()
        log_energy = torch.log1p(power.mean(dim=1, keepdim=True))
        mean = log_energy.mean(dim=2, keepdim=True)
        std = log_energy.std(dim=2, keepdim=True, unbiased=False)
        normalized_energy = (log_energy - mean) / (std + 1e-5)
        log_gain = self.max_log_gain * torch.tanh(
            self.energy_controller(normalized_energy)
        )
        return torch.exp(log_gain)

    def analysis(self, spectrum):
        compressed = super().analysis(spectrum)
        low = compressed[:, :, :self.low_bins, :, :]
        high = compressed[:, :, self.low_bins:, :, :]
        gain = self._high_band_gain(high)
        self.last_high_band_gain = gain
        return torch.cat([low, high * gain.unsqueeze(-1)], dim=2)

    def forward(self, spectrum):
        return self.analysis(spectrum)

    def extra_repr(self):
        return (
            f"num_freqs={self.num_freqs}, compressed_freqs={self.compressed_freqs}, "
            f"low_bins={self.low_bins}, high_erb_bands={self.high_erb_bands}, "
            f"max_log_gain={self.max_log_gain}"
        )

