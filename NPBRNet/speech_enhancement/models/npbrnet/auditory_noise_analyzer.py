import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .noise_adaptive_band import CausalNoiseEstimator
except ImportError:
    from noise_adaptive_band import CausalNoiseEstimator


def hz_to_erb(frequency_hz):
    """Convert Hz to the ERB-rate scale used by Glasberg and Moore."""
    frequency_hz = torch.as_tensor(frequency_hz)
    return 21.4 * torch.log10(1.0 + 0.00437 * frequency_hz)


def erb_to_hz(erb_rate):
    """Convert ERB-rate values back to Hz."""
    erb_rate = torch.as_tensor(erb_rate)
    return (torch.pow(10.0, erb_rate / 21.4) - 1.0) / 0.00437


def build_erb_filterbank(sample_rate, fft_len, num_bands, min_hz=0.0, max_hz=None):
    """Build analysis and synthesis matrices with complete frequency coverage.

    analysis:  [K, F], each ERB band's weighted average over linear bins.
    synthesis: [K, F], overlapping bands sum to one at every linear bin.
    """
    if num_bands < 3:
        raise ValueError("num_bands must be at least 3")
    nyquist = sample_rate / 2.0
    max_hz = nyquist if max_hz is None else min(float(max_hz), nyquist)
    if not 0.0 <= min_hz < max_hz:
        raise ValueError("expected 0 <= min_hz < max_hz <= Nyquist")

    num_freqs = fft_len // 2 + 1
    frequencies = torch.linspace(0.0, nyquist, num_freqs, dtype=torch.float32)
    erb_frequencies = hz_to_erb(frequencies)
    erb_edges = torch.linspace(
        hz_to_erb(torch.tensor(float(min_hz))).item(),
        hz_to_erb(torch.tensor(float(max_hz))).item(),
        num_bands + 2,
        dtype=torch.float32,
    )

    filters = []
    for band in range(num_bands):
        left, center, right = erb_edges[band:band + 3]
        rising = (erb_frequencies - left) / (center - left + 1e-8)
        falling = (right - erb_frequencies) / (right - center + 1e-8)
        filters.append(torch.minimum(rising, falling).clamp_min(0.0))
    raw = torch.stack(filters, dim=0)

    # The end bins can otherwise be exactly zero because they lie on triangle edges.
    raw[0, frequencies <= erb_to_hz(erb_edges[1])] = torch.maximum(
        raw[0, frequencies <= erb_to_hz(erb_edges[1])],
        torch.ones_like(raw[0, frequencies <= erb_to_hz(erb_edges[1])]),
    )
    raw[-1, frequencies >= erb_to_hz(erb_edges[-2])] = torch.maximum(
        raw[-1, frequencies >= erb_to_hz(erb_edges[-2])],
        torch.ones_like(raw[-1, frequencies >= erb_to_hz(erb_edges[-2])]),
    )

    analysis = raw / raw.sum(dim=1, keepdim=True).clamp_min(1e-8)
    synthesis = raw / raw.sum(dim=0, keepdim=True).clamp_min(1e-8)
    return analysis, synthesis


class ERBFilterBank(nn.Module):
    """Fixed differentiable ERB analysis and synthesis filterbank."""

    def __init__(self, sample_rate=16000, fft_len=640, num_bands=20):
        super().__init__()
        analysis, synthesis = build_erb_filterbank(sample_rate, fft_len, num_bands)
        self.num_freqs = fft_len // 2 + 1
        self.num_bands = num_bands
        self.register_buffer("analysis_matrix", analysis)
        self.register_buffer("synthesis_matrix", synthesis)

    def analysis(self, features):
        if features.ndim != 4 or features.size(2) != self.num_freqs:
            raise ValueError(f"expected [B, C, {self.num_freqs}, T]")
        return torch.einsum("bcft,kf->bckt", features, self.analysis_matrix)

    def synthesis(self, erb_features):
        if erb_features.ndim != 4 or erb_features.size(2) != self.num_bands:
            raise ValueError(f"expected [B, C, {self.num_bands}, T]")
        return torch.einsum("bckt,kf->bcft", erb_features, self.synthesis_matrix)


class PerceptualFrequencyCompressor(nn.Module):
    """Keep low-frequency bins and compress only the high-frequency region.

    Speech pitch, harmonics and the first formants below ``cutoff_hz`` retain
    their original FFT resolution.  Higher bins are projected onto a fixed ERB
    filterbank, which reduces all downstream U-Net MACs without trainable
    parameters.  The inverse projection expands a predicted complex mask back
    to the linear FFT grid.
    """

    def __init__(self, sample_rate=16000, fft_len=640, cutoff_hz=1500.0,
                 high_erb_bands=32):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.fft_len = int(fft_len)
        self.num_freqs = fft_len // 2 + 1
        bin_hz = sample_rate / float(fft_len)
        self.low_bins = int(math.floor(float(cutoff_hz) / bin_hz)) + 1
        self.low_bins = max(1, min(self.low_bins, self.num_freqs - 2))
        high_bins = self.num_freqs - self.low_bins
        self.high_erb_bands = int(min(max(3, high_erb_bands), high_bins))
        self.compressed_freqs = self.low_bins + self.high_erb_bands

        frequencies = torch.linspace(
            self.low_bins * bin_hz,
            sample_rate / 2.0,
            high_bins,
            dtype=torch.float32,
        )
        erb_frequency = hz_to_erb(frequencies)
        edges = torch.linspace(
            erb_frequency[0].item(),
            erb_frequency[-1].item(),
            self.high_erb_bands + 2,
            dtype=torch.float32,
        )
        filters = []
        for band in range(self.high_erb_bands):
            left, center, right = edges[band:band + 3]
            rising = (erb_frequency - left) / (center - left + 1e-8)
            falling = (right - erb_frequency) / (right - center + 1e-8)
            filters.append(torch.minimum(rising, falling).clamp_min(0.0))
        raw = torch.stack(filters, dim=0)
        # Make the first/last high-frequency bin exactly reconstructable.
        raw[0, 0] = 1.0
        raw[-1, -1] = 1.0
        analysis = raw / raw.sum(dim=1, keepdim=True).clamp_min(1e-8)
        synthesis = raw / raw.sum(dim=0, keepdim=True).clamp_min(1e-8)
        self.register_buffer("high_analysis_matrix", analysis)
        self.register_buffer("high_synthesis_matrix", synthesis)

    def compress_real(self, features):
        if features.ndim != 4 or features.size(2) != self.num_freqs:
            raise ValueError(f"expected [B, C, {self.num_freqs}, T]")
        low = features[:, :, :self.low_bins, :]
        high = torch.einsum(
            "bcft,kf->bckt",
            features[:, :, self.low_bins:, :],
            self.high_analysis_matrix,
        )
        return torch.cat([low, high], dim=2)

    def expand_real(self, compressed):
        if compressed.ndim != 4 or compressed.size(2) != self.compressed_freqs:
            raise ValueError(
                f"expected [B, C, {self.compressed_freqs}, T]"
            )
        low = compressed[:, :, :self.low_bins, :]
        high = torch.einsum(
            "bckt,kf->bcft",
            compressed[:, :, self.low_bins:, :],
            self.high_synthesis_matrix,
        )
        return torch.cat([low, high], dim=2)

    def analysis(self, spectrum):
        if spectrum.ndim != 5 or spectrum.size(-1) != 2:
            raise ValueError("expected complex spectrum [B, C, F, T, 2]")
        real = self.compress_real(spectrum[..., 0])
        imag = self.compress_real(spectrum[..., 1])
        return torch.stack([real, imag], dim=-1)

    def synthesis(self, compressed_spectrum):
        if compressed_spectrum.ndim != 5 or compressed_spectrum.size(-1) != 2:
            raise ValueError("expected compressed complex spectrum [B, C, K, T, 2]")
        real = self.expand_real(compressed_spectrum[..., 0])
        imag = self.expand_real(compressed_spectrum[..., 1])
        return torch.stack([real, imag], dim=-1)

    def compress_guidance(self, guidance):
        """Copy analyzer output and move full-resolution maps to the hybrid grid."""
        compressed = dict(guidance)
        for key in ("power", "noise_probability", "noise_psd", "posterior_snr"):
            if key in compressed:
                compressed[key] = self.compress_real(compressed[key])
        if "band_masks" in compressed:
            masks = self.compress_real(compressed["band_masks"])
            compressed["band_masks"] = masks / masks.sum(
                dim=1, keepdim=True
            ).clamp_min(1e-8)
        return compressed


class AuditoryBandRouter(nn.Module):
    """Route ERB micro-bands to speech, overlap, and noise experts.

    The analytic prior makes the initial routing interpretable. A zero-initialized
    residual network can subsequently adapt it using the enhancement objective.
    """

    def __init__(self, sample_rate=16000, num_bands=20, hidden_channels=12):
        super().__init__()
        edge_erb = torch.linspace(
            hz_to_erb(torch.tensor(0.0)).item(),
            hz_to_erb(torch.tensor(sample_rate / 2.0)).item(),
            num_bands + 2,
        )
        centers_hz = erb_to_hz(edge_erb[1:-1])
        # Preserve pitch/harmonics and emphasize the 1--4 kHz intelligibility area.
        low_cut = torch.sigmoid((centers_hz - 80.0) / 80.0)
        high_rolloff = 1.0 - 0.35 * torch.sigmoid((centers_hz - 6000.0) / 800.0)
        clarity = torch.exp(
            -0.5
            * ((torch.log(centers_hz.clamp_min(50.0)) - math.log(2200.0)) / 0.75).square()
        )
        importance = (0.25 + 0.45 * low_cut + 0.30 * clarity) * high_rolloff
        self.register_buffer("auditory_importance", importance.clamp(0.05, 1.0))

        self.residual_router = nn.Sequential(
            nn.Conv2d(4, hidden_channels, kernel_size=1),
            nn.PReLU(hidden_channels),
            nn.Conv2d(hidden_channels, 3, kernel_size=1),
        )
        nn.init.zeros_(self.residual_router[-1].weight)
        nn.init.zeros_(self.residual_router[-1].bias)

    def forward(self, erb_noise_probability, erb_noise_psd, erb_posterior_snr):
        if not (
            erb_noise_probability.shape
            == erb_noise_psd.shape
            == erb_posterior_snr.shape
        ):
            raise ValueError("all ERB descriptors must have the same [B, 1, K, T] shape")

        snr_db = 10.0 * torch.log10(erb_posterior_snr.clamp_min(1e-5))
        speech_likelihood = torch.sigmoid(snr_db / 4.0)
        noise_likelihood = erb_noise_probability.clamp(0.0, 1.0)
        importance = self.auditory_importance.to(erb_noise_psd).view(1, 1, -1, 1)

        speech_score = importance * speech_likelihood * (1.0 - 0.5 * noise_likelihood)
        noise_score = (
            (1.0 - 0.5 * importance)
            * noise_likelihood
            * torch.sigmoid(-snr_db / 4.0)
        )
        overlap_score = importance * (
            4.0 * speech_likelihood * (1.0 - speech_likelihood)
            + noise_likelihood * speech_likelihood
        )
        prior_logits = torch.log(
            torch.cat([speech_score, overlap_score, noise_score], dim=1).clamp_min(1e-5)
        )

        log_noise_psd = torch.log1p(erb_noise_psd)
        log_noise_psd = log_noise_psd - log_noise_psd.mean(dim=2, keepdim=True)
        router_features = torch.cat(
            [
                (snr_db / 20.0).clamp(-2.0, 2.0),
                noise_likelihood,
                log_noise_psd,
                importance.expand_as(log_noise_psd),
            ],
            dim=1,
        )
        erb_masks = torch.softmax(prior_logits + self.residual_router(router_features), dim=1)
        return erb_masks


class CausalNoisePSD(nn.Module):
    """Recursive noise PSD controlled by a neural noise posterior.

    A high noise probability uses faster adaptation. A low probability freezes
    the estimate more strongly so speech is less likely to leak into the PSD.
    """

    def __init__(self, alpha_noise=0.80, alpha_speech=0.98, eps=1e-8):
        super().__init__()
        if not 0.0 <= alpha_noise < alpha_speech < 1.0:
            raise ValueError("expected 0 <= alpha_noise < alpha_speech < 1")
        self.alpha_noise = float(alpha_noise)
        self.alpha_speech = float(alpha_speech)
        self.eps = eps
        self._stream_state = None

    def reset_streaming_state(self):
        self._stream_state = None

    def _update(self, power_frame, probability_frame, previous):
        alpha = (
            self.alpha_noise * probability_frame
            + self.alpha_speech * (1.0 - probability_frame)
        )
        return alpha * previous + (1.0 - alpha) * power_frame

    def forward(self, power, noise_probability):
        if power.shape != noise_probability.shape or power.ndim != 4:
            raise ValueError("power and noise_probability must share [B, 1, F, T]")
        previous = power[..., 0]
        estimates = []
        for frame in range(power.size(-1)):
            if frame > 0:
                previous = self._update(
                    power[..., frame], noise_probability[..., frame], previous
                )
            estimates.append(previous)
        return torch.stack(estimates, dim=-1).clamp_min(self.eps)

    def forward_streaming(self, power, noise_probability):
        if power.shape != noise_probability.shape or power.ndim != 4:
            raise ValueError("power and noise_probability must share [B, 1, F, T]")
        estimates = []
        for frame in range(power.size(-1)):
            power_frame = power[..., frame]
            probability_frame = noise_probability[..., frame]
            if self._stream_state is None:
                self._stream_state = power_frame
            else:
                self._stream_state = self._update(
                    power_frame, probability_frame, self._stream_state
                )
            estimates.append(self._stream_state)
        return torch.stack(estimates, dim=-1).clamp_min(self.eps)


class AuditoryNoiseAnalyzer(nn.Module):
    """Causal noise analysis without modifying the complex input spectrum."""

    def __init__(self, sample_rate=16000, fft_len=640, erb_bands=20, noise_hidden=12):
        super().__init__()
        self.noise_estimator = CausalNoiseEstimator(noise_hidden)
        self.noise_psd_estimator = CausalNoisePSD()
        self.erb = ERBFilterBank(sample_rate, fft_len, erb_bands)
        self.router = AuditoryBandRouter(sample_rate, erb_bands)

    def reset_streaming_state(self):
        self.noise_psd_estimator.reset_streaming_state()

    def _analyze(self, x, streaming=False):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected complex spectrum [B, C, F, T, 2]")
        power = (x[..., 0].square() + x[..., 1].square()).mean(dim=1, keepdim=True)
        noise_probability = self.noise_estimator(x)
        psd_fn = (
            self.noise_psd_estimator.forward_streaming
            if streaming else self.noise_psd_estimator.forward
        )
        noise_psd = psd_fn(power, noise_probability)
        posterior_snr = power / noise_psd.clamp_min(1e-8)
        erb_power = self.erb.analysis(power)
        erb_noise_psd = self.erb.analysis(noise_psd)
        erb_noise_probability = self.erb.analysis(noise_probability)
        erb_posterior_snr = erb_power / erb_noise_psd.clamp_min(1e-8)
        erb_band_masks = self.router(
            erb_noise_probability, erb_noise_psd, erb_posterior_snr
        )
        # Treat the three routing classes as channels during ERB synthesis.
        band_masks = self.erb.synthesis(erb_band_masks)
        band_masks = band_masks / band_masks.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return {
            "power": power,
            "noise_probability": noise_probability,
            "noise_psd": noise_psd,
            "posterior_snr": posterior_snr.clamp(0.0, 1e4),
            "erb_power": erb_power,
            "erb_noise_psd": erb_noise_psd,
            "erb_noise_probability": erb_noise_probability,
            "erb_posterior_snr": erb_posterior_snr,
            "erb_band_masks": erb_band_masks,
            "band_masks": band_masks,
            "auditory_importance": self.router.auditory_importance,
        }

    def forward(self, x):
        return self._analyze(x, streaming=False)

    def forward_streaming(self, x):
        return self._analyze(x, streaming=True)


class CausalComplexBandExpert(nn.Module):
    """Complex residual expert with a band-specific causal receptive field.

    The depthwise stage learns local time-frequency structure while the 1x1
    complex stage mixes channels.  Time is padded only on the left, therefore
    the block can also be used by an online enhancement model.
    """

    def __init__(self, channels, freq_kernel=3, temporal_kernel=3,
                 freq_dilation=1, temporal_dilation=1):
        super().__init__()
        if freq_kernel % 2 == 0:
            raise ValueError("freq_kernel must be odd")
        self.freq_padding = freq_dilation * (freq_kernel - 1) // 2
        self.time_padding = temporal_dilation * (temporal_kernel - 1)
        kernel_size = (freq_kernel, temporal_kernel)
        dilation = (freq_dilation, temporal_dilation)
        self.depthwise_real = nn.Conv2d(
            channels, channels, kernel_size, dilation=dilation,
            groups=channels, bias=False,
        )
        self.depthwise_imag = nn.Conv2d(
            channels, channels, kernel_size, dilation=dilation,
            groups=channels, bias=False,
        )
        self.pointwise_real = nn.Conv2d(channels, channels, 1, bias=False)
        self.pointwise_imag = nn.Conv2d(channels, channels, 1, bias=False)
        self.real_activation = nn.PReLU(channels)
        self.imag_activation = nn.PReLU(channels)

    @staticmethod
    def _complex_conv(real, imag, real_conv, imag_conv):
        return (
            real_conv(real) - imag_conv(imag),
            real_conv(imag) + imag_conv(real),
        )

    def forward(self, x):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected [B, C, F, T, 2]")
        real, imag = x[..., 0], x[..., 1]
        padding = (self.time_padding, 0, self.freq_padding, self.freq_padding)
        real = F.pad(real, padding)
        imag = F.pad(imag, padding)
        real, imag = self._complex_conv(
            real, imag, self.depthwise_real, self.depthwise_imag
        )
        real, imag = self._complex_conv(
            real, imag, self.pointwise_real, self.pointwise_imag
        )
        return torch.stack(
            [self.real_activation(real), self.imag_activation(imag)], dim=-1
        )


class AuditoryBandRefiner(nn.Module):
    """Refine complex features according to perceptual speech/noise routing.

    ``guidance['band_masks']`` contains three soft masks in this order:
    speech-dominant, speech/noise overlap, and noise-dominant.  Experts use
    increasingly wide frequency context.  Learnable priorities are initialized
    to spend most capacity on speech and overlap bands and to modify pure-noise
    regions conservatively.
    """

    def __init__(self, channels, inference_top_k=2, use_noise_expert=False):
        super().__init__()
        experts = [
            CausalComplexBandExpert(channels, freq_kernel=3, temporal_kernel=3),
            CausalComplexBandExpert(channels, freq_kernel=5, temporal_kernel=3),
        ]
        if use_noise_expert:
            experts.append(CausalComplexBandExpert(
                channels, freq_kernel=5, temporal_kernel=3, freq_dilation=2
            ))
        self.experts = nn.ModuleList(experts)
        self.inference_top_k = max(1, min(int(inference_top_k), len(experts)))
        initial_priorities = torch.tensor([0.90, 0.70, 0.25])
        self.priority_logits = nn.Parameter(
            torch.logit(initial_priorities, eps=1e-4)
        )
        # A restrained residual scale keeps a newly enabled refiner close to
        # the original backbone while still allowing all experts to learn.
        self.residual_logit = nn.Parameter(torch.tensor(-2.0))

    @staticmethod
    def _resize_masks(masks, target_size):
        if masks.ndim != 4 or masks.size(1) != 3:
            raise ValueError("band masks must have shape [B, 3, F, T]")
        if masks.shape[-2:] != target_size:
            masks = F.interpolate(
                masks, size=target_size, mode="bilinear", align_corners=False
            )
        return masks / masks.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def forward(self, x, guidance):
        if x.ndim != 5 or x.size(-1) != 2:
            raise ValueError("expected complex features [B, C, F, T, 2]")
        masks = guidance["band_masks"] if isinstance(guidance, dict) else guidance
        masks = self._resize_masks(masks.to(x), x.shape[-3:-1])
        priorities = torch.sigmoid(self.priority_logits).to(x)

        correction = torch.zeros_like(x)
        if self.training or self.inference_top_k >= len(self.experts):
            active_indices = range(len(self.experts))
        else:
            # Select the most useful learned experts without pooling over the
            # current chunk. The posterior masks still route every TF bin, but
            # future frames cannot change which expert processes past frames.
            active_indices = torch.topk(
                priorities[:len(self.experts)], k=self.inference_top_k
            ).indices.tolist()
        for index in active_indices:
            mask = masks[:, index:index + 1, ..., None]
            # Apply the soft band mask once. Double masking behaves as mask^2
            # around boundaries and unnecessarily attenuates overlap speech.
            correction = correction + priorities[index] * mask * self.experts[index](x)
        return x + torch.sigmoid(self.residual_logit) * correction
