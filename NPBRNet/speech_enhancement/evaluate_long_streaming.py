"""Evaluate NPBRNet noise changes and stateful PyTorch streaming agreement."""
import argparse
import csv
from contextlib import ExitStack
from math import gcd
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
import soundfile as sf
import torch
import torch.nn.functional as F
import yaml

from models.npbrnet.auditory_noise_analyzer import CausalComplexBandExpert
from models.npbrnet.complex_nn import (
    ComplexAdaptiveCausalConv2d,
    ComplexAdaptiveCausalConvTranspose2d,
)
from models.npbrnet import NPBRNet
from models.npbrnet.noise_adaptive_band import CausalNoiseEstimator
from models.npbrnet.SCCM import SCCM


EARLY_SWITCH_SEC = 5
LATE_SWITCH_SEC = 60
POST_SWITCH_WINDOWS = ((0, 1), (1, 5), (5, 15), (15, 30), (30, 60))


def buffered_forward(forward, size, output_axis=-2):
    """Carry the minimum input history of a frame-aligned causal operator."""
    history = None

    def run(*inputs):
        nonlocal history
        count = inputs[0].size(-2)
        if history is not None:
            inputs = tuple(torch.cat((past, new), dim=-2) for past, new in zip(history, inputs))
        history = tuple(x[..., -size:, :].clone() for x in inputs)
        output = forward(*inputs)
        if isinstance(output, tuple):
            return tuple(x.narrow(output_axis, x.size(output_axis) - count, count) for x in output)
        return output.narrow(output_axis, output.size(output_axis) - count, count)

    return run


class RunningMeans:
    """Retain separate real and imaginary feature sums and frame counts."""

    def __init__(self):
        self.totals = [None, None]
        self.counts = [0, 0]
        self.part = 0

    def __call__(self, x):
        part = self.part
        self.part = 1 - part
        prefix = x.cumsum(dim=-1)
        if self.totals[part] is not None:
            prefix = prefix + self.totals[part]
        start = self.counts[part]
        stop = start + x.size(-1)
        self.totals[part] = prefix[..., -1:].clone()
        self.counts[part] = stop
        return prefix / torch.arange(start + 1, stop + 1, device=x.device, dtype=x.dtype)


def add_streaming_state(model, stack):
    model.auditory_analyzer.reset_streaming_state()
    for module in model.modules():
        output_axis = -2
        if isinstance(module, CausalNoiseEstimator):
            history = module.temporal_kernel - 1
            output_axis = -1
        elif isinstance(module, CausalComplexBandExpert):
            history = module.time_padding
        elif isinstance(module, SCCM):
            history = module.memory_size
        elif isinstance(module, (ComplexAdaptiveCausalConv2d, ComplexAdaptiveCausalConvTranspose2d)):
            conv = module.conv_re if hasattr(module, "conv_re") else module.tconv_re
            if conv.stride[-1] != 1:
                raise ValueError("This evaluation expects stride one in time")
            history = (conv.kernel_size[-1] - 1) * conv.dilation[-1]
        else:
            continue
        if history:
            forward = buffered_forward(module.forward, history, output_axis)
            stack.enter_context(patch.object(module, "forward", forward))

    stack.enter_context(patch.object(model.unet.tf_block, "_causal_mean", RunningMeans()))


def overlap_add(istft, spectrum, numerator_tail, denominator_tail):
    n_frames = spectrum.size(-1)
    stride = istft.stride
    num = F.conv_transpose1d(spectrum, istft.weight, stride=stride)
    windows = istft.window.square().expand(-1, -1, n_frames)
    den = F.conv_transpose1d(windows, istft.enframe, stride=stride)
    if numerator_tail is not None:
        overlap = numerator_tail.size(-1)
        num[..., :overlap] += numerator_tail
        den[..., :overlap] += denominator_tail
    boundary = n_frames * stride
    wav = num[..., :boundary] / (den[..., :boundary] + 1e-8)
    return wav, num[..., boundary:].clone(), den[..., boundary:].clone()


def enhance_stream(model, waveform, block_samples):
    """Accept successive audio blocks and retain bounded state until flush."""
    sample_buffer = waveform.new_empty((1, 0))
    numerator_tail = denominator_tail = None
    slices = []
    sample_count = waveform.size(-1)
    window, hop = model.win_len, model.win_inc
    with ExitStack() as patches:
        add_streaming_state(model, patches)
        for start in range(0, sample_count, block_samples):
            stop = min(start + block_samples, sample_count)
            sample_buffer = torch.cat((sample_buffer, waveform[..., start:stop]), dim=-1)
            if stop == sample_count:
                padding = max(window - sample_count, 0)
                if sample_count >= window:
                    padding = (window - sample_count) % hop
                sample_buffer = F.pad(sample_buffer, (0, padding))
            if sample_buffer.size(-1) < window:
                continue
            spec = model.stft(sample_buffer)
            sample_buffer = sample_buffer[..., spec.size(-1) * hop:].clone()
            complex_spec = torch.stack(spec.split(model.feat_dim, dim=1), dim=-1).unsqueeze(1)
            mask, _ = model._estimate_mask(complex_spec, streaming=True)
            real, imag = complex_spec[:, 0].unbind(-1)
            mask_real, mask_imag = mask[:, 0].unbind(-1)
            enhanced = torch.cat((
                real * mask_real - imag * mask_imag,
                real * mask_imag + imag * mask_real,
            ), dim=1)
            wav, numerator_tail, denominator_tail = overlap_add(
                model.istft, enhanced, numerator_tail, denominator_tail
            )
            slices.append(wav[0, 0])
        slices.append((numerator_tail / (denominator_tail + 1e-8))[0, 0])
    return torch.cat(slices)[:sample_count]


def speech_stream(files, rng, sample_rate, duration):
    remaining = duration * sample_rate
    chunks = []
    selected = []
    for index in rng.permutation(len(files)):
        path = files[index]
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim != 1:
            raise ValueError("Expected a mono reference: {}".format(path))
        if sr != sample_rate:
            divisor = gcd(sr, sample_rate)
            wav = resample_poly(wav, sample_rate // divisor, sr // divisor)
        piece = wav[:remaining]
        chunks.append(piece)
        selected.append(path.name)
        remaining -= piece.size
        if not remaining:
            break
    if remaining:
        raise ValueError("Insufficient clean speech for the requested duration")
    speech = np.concatenate(chunks)
    return speech * (10 ** (-25 / 20) / np.sqrt(np.mean(speech ** 2))), selected


def noise_mix(speech, rng, sample_rate, switch, snr, direction):
    noise = rng.standard_normal((2, speech.size))
    lowpassed = butter(4, 600, fs=sample_rate, output="sos")
    noise[1] = sosfilt(lowpassed, noise[1])
    a, b = noise if direction == "white-to-low-pass" else noise[::-1]
    result = speech.copy()
    for section, source in ((slice(None, switch), a), (slice(switch, None), b)):
        clean = speech[section]
        disturbance = source[section]
        gain = np.linalg.norm(clean) / (np.linalg.norm(disturbance) * 10 ** (snr / 20))
        result[section] += gain * disturbance
    return result


def si_snr(clean, estimate):
    target = clean.astype(np.float64) - clean.mean(dtype=np.float64)
    estimate = estimate.astype(np.float64) - estimate.mean(dtype=np.float64)
    projection = target * (np.dot(estimate, target) / np.dot(target, target))
    return 10 * np.log10((np.dot(projection, projection) + 1e-15) /
                        (np.dot(estimate - projection, estimate - projection) + 1e-15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--block-samples", type=int, default=16113)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.block_samples < 1 or args.repetitions < 1:
        parser.error("--block-samples and --repetitions must be positive")

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    model = NPBRNet(config).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    model.to(args.device)
    rate = config.sampling_rate
    files = sorted(args.clean_dir.glob("*.wav"))
    rng = np.random.default_rng(777)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    post_switch_sec = POST_SWITCH_WINDOWS[-1][1]
    long_sec = LATE_SWITCH_SEC + post_switch_sec
    short_samples = (EARLY_SWITCH_SEC + post_switch_sec) * rate
    fields = [
        "repetition", "direction", "snr_db", "clean_utterances", "block_samples",
        "early_switch_sec", "late_switch_sec", "post_switch_sec",
    ]
    for begin, end in POST_SWITCH_WINDOWS:
        fields.extend("{}_{}_{}_sisnri".format(age, begin, end) for age in ("early", "late"))
    fields.extend(("max_abs_error", "relative_l2", "whole_sisnr", "stream_sisnr"))
    with args.output.open("x", newline="") as handle, torch.inference_mode():
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for repetition in range(args.repetitions):
            speech, selected = speech_stream(files, rng, rate, long_sec)
            for direction in ("white-to-low-pass", "low-pass-to-white"):
                for snr in (-5, 0, 5):
                    noisy = noise_mix(speech, rng, rate, LATE_SWITCH_SEC * rate, snr, direction)
                    waveform = torch.as_tensor(noisy, dtype=torch.float32, device=args.device).unsqueeze(0)
                    whole = model.inference(waveform).cpu().numpy()
                    streaming = enhance_stream(model, waveform, args.block_samples).cpu().numpy()
                    early = enhance_stream(model, waveform[..., -short_samples:], args.block_samples).cpu().numpy()
                    if not all(np.isfinite(output).all() for output in (whole, streaming, early)):
                        raise ValueError("Non-finite enhancement output")
                    error = whole.astype(np.float64) - streaming
                    row = dict(
                        repetition=repetition + 1, direction=direction, snr_db=snr,
                        clean_utterances=" ".join(selected), block_samples=args.block_samples,
                        early_switch_sec=EARLY_SWITCH_SEC, late_switch_sec=LATE_SWITCH_SEC,
                        post_switch_sec=post_switch_sec,
                        max_abs_error=np.max(np.abs(error)),
                        relative_l2=np.linalg.norm(error) / np.linalg.norm(whole.astype(np.float64)),
                        whole_sisnr=si_snr(speech, whole),
                        stream_sisnr=si_snr(speech, streaming),
                    )
                    for begin, end in POST_SWITCH_WINDOWS:
                        late_span = slice((LATE_SWITCH_SEC + begin) * rate, (LATE_SWITCH_SEC + end) * rate)
                        early_span = slice((EARLY_SWITCH_SEC + begin) * rate, (EARLY_SWITCH_SEC + end) * rate)
                        clean = speech[late_span]
                        baseline = si_snr(clean, noisy[late_span])
                        row["early_{}_{}_sisnri".format(begin, end)] = si_snr(clean, early[early_span]) - baseline
                        row["late_{}_{}_sisnri".format(begin, end)] = si_snr(clean, streaming[late_span]) - baseline
                    writer.writerow(row)
                    handle.flush()
                    print(
                        "{} {} {:+} dB: rel-L2 {:.3e}, SI-SNRi 0-1 s early {:.3f} / late {:.3f}".format(
                            repetition + 1, direction, snr, row["relative_l2"],
                            row["early_0_1_sisnri"], row["late_0_1_sisnri"],
                        ), flush=True,
                    )


if __name__ == "__main__":
    main()
