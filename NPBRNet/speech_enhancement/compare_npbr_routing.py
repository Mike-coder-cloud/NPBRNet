"""Compare adaptive and uniform routing in a fixed NPBRNet checkpoint."""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import yaml

from evaluate_long_streaming import si_snr
from models.npbrnet import NPBRNet
from visualize_npbr_routing import DURATION, STAGES, make_mixture


def uniform_routes(posterior, noise_psd, posterior_snr):
    return posterior.new_full((posterior.size(0), 3, *posterior.shape[2:]), 1 / 3)


def choose_clips(directory, example):
    rng = np.random.default_rng(123)
    selected = [example]
    groups = {}
    for path in sorted(directory.glob("*.wav")):
        if path == example:
            continue
        metadata = sf.info(str(path))
        if metadata.duration >= DURATION and metadata.channels == 1:
            groups.setdefault(path.stem.split("_")[0], []).append(path)
    for speaker, candidates in sorted(groups.items()):
        amount = 5 if speaker == example.stem.split("_")[0] else 6
        selected.extend(candidates[i] for i in rng.choice(len(candidates), amount, replace=False))
    return selected


def spectral_power(model, wav):
    stft = model.stft(torch.as_tensor(wav).unsqueeze(0))[0]
    real, imag = stft.split(model.feat_dim, dim=0)
    return (real.square() + imag.square()).cpu().numpy()


def make_figure(output, rate, model, clean, noisy, uniform, adaptive):
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
        "font.size": 8.0, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.65,
    })
    duration = len(clean) / rate
    breaks = np.arange(1, len(STAGES)) * DURATION
    fig = plt.figure(figsize=(7.2, 6.4))
    layout = fig.add_gridspec(
        3, 3, left=0.09, right=0.93, bottom=0.09, top=0.91, hspace=0.53, wspace=0.26,
        height_ratios=[0.65, 1, 1], width_ratios=[1, 1, 0.04],
    )
    waveform_grid = layout[0, :2].subgridspec(2, 1, hspace=0.10)
    peak = max(np.max(np.abs(clean)), np.max(np.abs(noisy))) * 1.05
    step = 80
    centers = (np.arange(len(clean) // step) + 0.5) * step / rate
    for i, (name, audio, color) in enumerate((("Clean", clean, "#22577a"), ("Noisy", noisy, "#343847"))):
        ax = fig.add_subplot(waveform_grid[i])
        groups = audio.reshape(-1, step)
        ax.fill_between(centers, groups.min(axis=1), groups.max(axis=1), color=color, linewidth=0)
        ax.set(xlim=(0, duration), ylim=(-peak, peak), ylabel=name, xticks=[], yticks=[])
        ax.spines["left"].set_visible(False)
        for boundary in breaks:
            ax.axvline(boundary, linewidth=0.7, linestyle=":", color="#666666")
        if i == 0:
            ax.set_title("a  Controlled mixture", loc="left", fontweight="bold", pad=17)
            names = ("Noise only", "+10 dB", "0 dB", "-10 dB", "Noise only, +6 dB")
            for k, name in enumerate(names):
                ax.text((k + 0.5) * DURATION, 1.08, name, va="bottom", ha="center",
                        transform=ax.get_xaxis_transform(), fontsize=7.5)

    clips = (clean, noisy, uniform, adaptive)
    panels = ("b  Clean reference", "c  Noisy mixture", "d  Uniform routing", "e  Adaptive routing")
    spectra = [spectral_power(model, clip) for clip in clips]
    freqs_khz = np.arange(model.feat_dim) * rate / model.fft_len / 1000
    use_freq = freqs_khz <= 4
    reference = max(float(p[use_freq].max()) for p in spectra)
    floor = reference * 1e-6
    x0 = (model.win_len - model.win_inc - 1) / (2 * rate)
    x1 = (model.win_len + (2 * spectra[0].shape[-1] - 1) * model.win_inc - 1) / (2 * rate)
    half_bin = rate / model.fft_len / 2000
    for i, (title, power) in enumerate(zip(panels, spectra)):
        row, col = divmod(i, 2)
        ax = fig.add_subplot(layout[row + 1, col])
        db = 10 * np.log10(np.maximum(power[use_freq], floor) / reference)
        image = ax.imshow(
            db, origin="lower", aspect="auto", interpolation="nearest", cmap="magma",
            extent=(x0, x1, -half_bin, freqs_khz[use_freq][-1] + half_bin), vmin=-60, vmax=0,
        )
        ax.set(xlim=(0, duration), ylim=(0, 4), xticks=[0, 1.2, 2.4, 3.6, 4.8, 6],
               yticks=[0, 1, 2, 3, 4])
        ax.set_title(title, loc="left", fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency (kHz)")
        else:
            ax.tick_params(labelleft=False)
        if row == 1:
            ax.set_xlabel("Time (s)")
        for boundary in breaks:
            ax.axvline(boundary, linewidth=0.55, linestyle=":", color="white", alpha=0.55)
    axis = fig.add_subplot(layout[1:, 2])
    fig.colorbar(image, cax=axis, ticks=[-60, -40, -20, 0], label="Relative STFT power (dB)")
    fig.savefig(output / "npbr_spectrogram_comparison.pdf")
    fig.savefig(output / "npbr_spectrogram_comparison.png", dpi=300)
    fig.savefig(output / "npbr_spectrogram_comparison.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--clean-dir", required=True, type=Path)
    parser.add_argument("--example", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    model = NPBRNet(config).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = {(k[7:] if k.startswith("module.") else k): v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    rate = config.sampling_rate
    length = round(rate * DURATION)
    clips = choose_clips(args.clean_dir, args.example)
    scores = []
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for clip in clips:
            clean, _, noisy = make_mixture(clip, rate)
            waveform = torch.as_tensor(noisy).unsqueeze(0)
            adaptive = model.inference(waveform).numpy()
            with patch.object(model.auditory_analyzer.router, "forward", uniform_routes):
                uniform = model.inference(waveform).numpy()
            assert np.isfinite(adaptive).all() and np.isfinite(uniform).all()
            if clip == args.example:
                make_figure(args.output_dir, rate, model, clean, noisy, uniform, adaptive)
                np.savez_compressed(args.output_dir / "visual_example.npz", sample_rate=rate,
                                    clean=clean, noisy=noisy, uniform=uniform, adaptive=adaptive)
            for i, (_, snr) in enumerate(STAGES):
                if snr is None:
                    continue
                segment = slice(i * length, (i + 1) * length)
                speech = clean[segment]
                noisy_score = si_snr(speech, noisy[segment])
                adaptive_score = si_snr(speech, adaptive[segment]) - noisy_score
                uniform_score = si_snr(speech, uniform[segment]) - noisy_score
                scores.append(dict(utterance=clip.name, nominal_snr_db=snr,
                                   adaptive_si_snri_db=adaptive_score,
                                   uniform_si_snri_db=uniform_score,
                                   adaptive_minus_uniform_db=adaptive_score - uniform_score))
            print(clip.name, "evaluated", flush=True)

    with (args.output_dir / "paired_si_snri.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    main()
