"""Plot a controlled, reproducible acoustic test of the trained NPBR router."""
import argparse
import csv
from math import gcd
from pathlib import Path
from types import SimpleNamespace

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import yaml
from scipy.signal import butter, resample_poly, sosfilt

from models.npbrnet import NPBRNet


STAGES = (
    ("Noise only", None),
    ("+10 dB", 10),
    ("0 dB", 0),
    ("-10 dB", -10),
    ("Noise only / +6 dB step", None),
)
DURATION = 1.2
ROUTES = ("Speech", "Overlap", "Noise")


def make_mixture(path, rate):
    source, sample_rate = sf.read(str(path), dtype="float32")
    if source.ndim != 1:
        raise ValueError("Use a mono clean speech waveform")
    divisor = gcd(sample_rate, rate)
    speech = resample_poly(source, rate // divisor, sample_rate // divisor)
    size = round(rate * DURATION)
    if len(speech) < size:
        raise ValueError("Clean speech must be at least 1.2 s")
    energy_prefix = np.concatenate(([0.0], np.cumsum(speech ** 2, dtype=np.float64)))
    start = int(np.argmax(energy_prefix[size:] - energy_prefix[:-size]))
    speech = speech[start:start + size].copy()
    fade = np.hanning(2 * round(0.01 * rate))
    speech[:fade.size // 2] *= fade[:fade.size // 2]
    speech[-fade.size // 2:] *= fade[fade.size // 2:]

    random = np.random.default_rng(777)
    white = random.standard_normal(len(STAGES) * size)
    lowpass = butter(4, 1600, fs=rate, output="sos")
    noise = sosfilt(lowpass, white) + 0.25 * white
    noise *= 0.02 / np.sqrt(np.mean(noise ** 2))
    noise[-size:] *= 2.0
    clean = np.zeros_like(noise)
    for k, (_, snr) in enumerate(STAGES):
        if snr is not None:
            section = slice(k * size, (k + 1) * size)
            gain = np.linalg.norm(noise[section]) * 10 ** (snr / 20) / np.linalg.norm(speech)
            clean[section] = gain * speech
    clean, noise = clean.astype(np.float32), noise.astype(np.float32)
    return clean, noise, clean + noise


def analyze(model, clean, noise, mixture):
    erbs = model.auditory_analyzer.erb

    def stft(wav):
        spec = model.stft(torch.as_tensor(wav).unsqueeze(0))
        return torch.stack(spec.split(model.feat_dim, dim=1), dim=-1).unsqueeze(1)

    with torch.inference_mode():
        estimated = model.auditory_analyzer(stft(mixture))
        speech_power = stft(clean).square().sum(dim=-1)
        noise_power = stft(noise).square().sum(dim=-1)
        oracle = erbs.analysis(noise_power / (speech_power + noise_power + 1e-6))
        actual_psd = erbs.analysis(noise_power)

    q_est = estimated["erb_noise_probability"][0, 0].numpy()
    q_ref = oracle[0, 0].numpy()
    psd_est = estimated["erb_noise_psd"][0, 0].numpy()
    psd_ref = actual_psd[0, 0].numpy()
    weights = estimated["erb_band_masks"][0].numpy()
    assert np.isfinite(weights).all() and np.allclose(weights.sum(axis=0), 1, atol=2e-7)
    assert all(np.isfinite(x).all() for x in (q_est, q_ref, psd_est, psd_ref))
    return q_ref, q_est, psd_ref, psd_est, weights


def mean_trailing(x, window):
    cumulative = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    ends = np.arange(1, len(x) + 1)
    starts = np.maximum(0, ends - window)
    return (cumulative[ends] - cumulative[starts]) / (ends - starts)


def plot(path, rate, config, signals, arrays):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 7,
        "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.6, "legend.frameon": False,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "savefig.facecolor": "white",
    })
    q_ref, q_est, p_ref, p_est, weights = arrays
    duration = len(signals[0]) / rate
    frames = (np.arange(q_ref.shape[-1]) * config.win_inc + (config.win_len - 1) / 2) / rate
    x0, x1 = frames[0] - config.win_inc / (2 * rate), frames[-1] + config.win_inc / (2 * rate)
    breaks = np.arange(1, len(STAGES)) * DURATION
    fig = plt.figure(figsize=(7.2, 5.4))
    layout = fig.add_gridspec(
        3, 4, left=0.09, right=0.93, bottom=0.085, top=0.90,
        height_ratios=[1.25, 1.0, 1.0], width_ratios=[1, 1, 1, 0.045],
        hspace=0.50, wspace=0.32,
    )
    waveaxes = layout[0, :3].subgridspec(3, 1, hspace=0.12)
    peak = max(np.max(np.abs(trace)) for trace in signals) * 1.06
    envelope_step = 80
    time = (np.arange(len(signals[0]) // envelope_step) + 0.5) * envelope_step / rate
    for i, (name, signal, color) in enumerate(zip(
        ("Clean", "Noise", "Mixture"), signals, ("#22577a", "#6d737a", "#333440")
    )):
        ax = fig.add_subplot(waveaxes[i])
        pieces = signal.reshape(-1, envelope_step)
        ax.fill_between(time, pieces.min(axis=1), pieces.max(axis=1), color=color, linewidth=0)
        for boundary in breaks:
            ax.axvline(boundary, color="#999999", linestyle=":", linewidth=0.7)
        ax.set(xlim=(0, duration), ylim=(-peak, peak), ylabel=name, yticks=[], xticks=[])
        ax.spines["left"].set_visible(False)
        if i == 0:
            ax.set_title("a  Controlled input waveforms", loc="left", fontweight="bold", pad=18)
            for k, item in enumerate(STAGES):
                name = item[0].replace(" / ", ", ")
                ax.text((k + 0.5) * DURATION, 1.10, name, va="bottom", ha="center",
                        transform=ax.get_xaxis_transform(), fontsize=7)

    def heatmap(spec, data, title, ylabel=""):
        ax = fig.add_subplot(spec)
        image = ax.imshow(
            data, origin="lower", aspect="auto", interpolation="nearest",
            extent=(x0, x1, 0.5, data.shape[0] + 0.5), cmap="cividis", vmin=0, vmax=1,
        )
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set(xlim=(0, duration), xticks=[0, 2, 4, 6], yticks=[1, 12, 24], ylabel=ylabel)
        for boundary in breaks:
            ax.axvline(boundary, color="white", alpha=0.7, linestyle=":", linewidth=0.65)
        return ax, image

    ref, _ = heatmap(layout[1, 0], q_ref, "b  Reference noise ratio", "ERB band")
    est, _ = heatmap(layout[1, 1], q_est, "c  Estimated posterior")
    est.tick_params(labelleft=False)
    psd = fig.add_subplot(layout[1, 2])
    window = round(0.2 * rate / config.win_inc)
    psd.plot(frames, 10 * np.log10(np.maximum(mean_trailing(p_ref.mean(axis=0), window), 1e-8)),
             color="#55595f", linestyle="--", label="Reference", linewidth=1.0)
    psd.plot(frames, 10 * np.log10(np.maximum(p_est.mean(axis=0), 1e-8)),
             color="#1b6595", label="Estimate", linewidth=1.0)
    for boundary in breaks:
        psd.axvline(boundary, color="#999999", linestyle=":", linewidth=0.65)
    psd.set(xlim=(0, duration), xticks=[0, 2, 4, 6], ylabel="Power (dB)")
    psd.set_title("d  ERB-mean noise PSD", loc="left", fontweight="bold")
    psd.legend(loc="upper right", fontsize=6.7, handlelength=1.6)

    for k, route in enumerate(ROUTES):
        ax, image = heatmap(
            layout[2, k], weights[k], "{}  {} route".format("efg"[k], route),
            "ERB band" if k == 0 else "",
        )
        ax.set_xlabel("Time (s)")
        if k:
            ax.tick_params(labelleft=False)
    scale = fig.add_subplot(layout[1:, 3])
    fig.colorbar(image, cax=scale, ticks=(0, 0.5, 1), label="Ratio / routing weight")
    fig.savefig(path / "npbr_routing_waveforms.pdf")
    fig.savefig(path / "npbr_routing_waveforms.svg")
    fig.savefig(path / "npbr_routing_waveforms.png", dpi=300)
    plt.close(fig)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    model = NPBRNet(config).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = {(key[7:] if key.startswith("module.") else key): value
             for key, value in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)

    signals = make_mixture(args.clean, config.sampling_rate)
    arrays = analyze(model, *signals)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    frames = plot(args.output_dir, config.sampling_rate, config, signals, arrays)
    q_ref, q_est, p_ref, p_est, weights = arrays
    with (args.output_dir / "stage_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("stage", "reference_ratio", "estimated_posterior", "speech", "overlap", "noise"))
        for i, (stage, _) in enumerate(STAGES):
            selected = (frames >= i * DURATION) & (frames < (i + 1) * DURATION)
            values = [q_ref[:, selected].mean(), q_est[:, selected].mean()]
            values.extend(weights[:, :, selected].mean(axis=(1, 2)))
            writer.writerow((stage, *values))
            print(stage, *["{:.3f}".format(value) for value in values])
    np.savez_compressed(
        args.output_dir / "source_data.npz", time_sec=frames, sample_rate=config.sampling_rate,
        clean=signals[0], noise=signals[1], mixture=signals[2],
        reference_noise_ratio=q_ref, estimated_noise_posterior=q_est,
        reference_noise_power=p_ref, estimated_noise_psd=p_est, routing_weights=weights,
    )


if __name__ == "__main__":
    main()
