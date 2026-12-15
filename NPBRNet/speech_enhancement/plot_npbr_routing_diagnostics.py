"""Render a controlled NPBR diagnostic example from the saved experimental arrays."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROUTE_NAMES = ("Speech", "Overlap", "Noise")
ROUTE_COLORS = ("#186488", "#ad551c", "#65598f")
ROUTE_STYLES = ("-", "--", "-.")
PHASE_NAMES = ("Noise only", "+10 dB", "0 dB", "−10 dB", "Noise step (+6 dB)", "Speech only")


def trailing_mean(values, length):
    cumulative = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    end = np.arange(1, cumulative.size)
    start = np.maximum(0, end - length)
    return (cumulative[end] - cumulative[start]) / (end - start)


def plot_example(directory, destination):
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    with np.load(directory / metadata["example_trace"], allow_pickle=False) as archive:
        data = {key: archive[key] for key in (
            "time_sec", "sample_rate", "clean", "noise", "mixture",
            "reference_noise_ratio", "estimated_posterior", "reference_noise_power",
            "estimated_noise_psd", "adaptive_weights", "prior_only_weights",
        )}
    time = data["time_sec"]
    fs = int(data["sample_rate"])
    duration = data["mixture"].size / fs
    edges = np.linspace(0, duration, len(PHASE_NAMES) + 1)
    dt = float(np.median(np.diff(time)))
    if not np.allclose(np.diff(time), dt) or not np.isclose(duration, metadata["stage_duration_s"] * len(PHASE_NAMES)):
        raise ValueError("The trace does not match the phase timing")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.linewidth": 0.7, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False, "axes.unicode_minus": True,
    })
    fig = plt.figure(figsize=(7.2, 8.7))
    grid = fig.add_gridspec(4, 2, left=0.13, right=0.93, bottom=0.074, top=0.933, hspace=0.62,
                           wspace=0.27, height_ratios=(1.75, 0.9, 0.81, 0.98))

    def finish(ax, line_color="#a3adb5"):
        ax.set(xlim=(0, duration), xticks=edges)
        ax.tick_params(length=2.5)
        for boundary in edges[1:-1]:
            ax.axvline(boundary, color=line_color, linestyle=":", linewidth=0.75, zorder=2)

    wave_grid = grid[0, :].subgridspec(3, 1, hspace=0.32)
    waveform_limit = 1.03 * max(float(np.abs(data[key]).max()) for key in ("clean", "mixture"))
    samples = np.arange(data["clean"].size) / fs
    for i, (key, label, color) in enumerate((
            ("clean", "Clean", "#186488"), ("noise", "Noise", "#ad551c"), ("mixture", "Mixture", "#333b45"))):
        waveform = fig.add_subplot(wave_grid[i, 0])
        limit = 1.03 * float(np.abs(data[key]).max()) if key == "noise" else waveform_limit
        power_of_ten = 10 ** np.floor(np.log10(limit))
        ticks = np.array([1, 2, 5]) * power_of_ten
        tick = float(ticks[ticks <= limit].max())
        for left, right in zip(edges[::2], edges[1::2]):
            waveform.axvspan(left, right, color="#f1f4f7", linewidth=0, zorder=0)
        waveform.plot(samples, data[key], color=color, linewidth=0.42, rasterized=True)
        waveform.set(ylim=(-limit, limit), yticks=[-tick, 0, tick])
        waveform.set_ylabel(label, rotation=0, rotation_mode="anchor", ha="right", va="center", labelpad=8)
        finish(waveform)
        if i == 2:
            waveform.set_xlabel("Time (s)")
        else:
            waveform.tick_params(axis="x", bottom=False, labelbottom=False)
            waveform.spines["bottom"].set_visible(False)
        if i == 0:
            waveform.set_title("a   Input waveforms (noise shown on an expanded amplitude scale)", loc="left", pad=19, fontweight="bold")
            for left, right, name in zip(edges[:-1], edges[1:], PHASE_NAMES):
                waveform.text((left + right) / 2, 1.11, name, ha="center", va="bottom",
                              transform=waveform.get_xaxis_transform(), fontsize=7)

    for col, (key, label) in enumerate((
            ("reference_noise_ratio", "b   Reference noise ratio"),
            ("estimated_posterior", "c   Estimated noise posterior"))):
        ax = fig.add_subplot(grid[1, col])
        values = data[key]
        image = ax.imshow(values, origin="lower", aspect="auto", vmin=0, vmax=1,
                          extent=(time[0] - dt / 2, time[-1] + dt / 2, 0.5, values.shape[0] + 0.5),
                          cmap="cividis", interpolation="nearest")
        finish(ax, line_color="#e3e8eb")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.set(yticks=[1, 12, 24])
        if col == 0:
            ax.set_ylabel("ERB band")
        else:
            colorbar = fig.colorbar(image, cax=ax.inset_axes([1.035, 0, 0.027, 1]))
            colorbar.set_ticks([0, 0.5, 1])

    psd = fig.add_subplot(grid[2, :])
    window = round(0.2 / dt)
    for key, label, color, style in (
            ("reference_noise_power", "Reference", "#535e69", "--"),
            ("estimated_noise_psd", "Estimate", "#186488", "-")):
        power = trailing_mean(data[key].mean(axis=0), window)
        # Zero reference power is outside the dB scale during the speech-only stage.
        db = 10 * np.log10(np.where(power > 0, power, np.nan))
        psd.plot(time, db, color=color, linestyle=style, linewidth=1.15, label=label)
    finish(psd)
    psd.set_title("d   Noise power and estimated PSD (200-ms trailing means)", loc="left", fontweight="bold")
    psd.set_ylabel("ERB-mean power (dB)")
    psd.legend(loc="lower left", ncol=2)

    for col, (key, title) in enumerate((
            ("adaptive_weights", "e   Full adaptive routing"), ("prior_only_weights", "f   Analytic prior only"))):
        ax = fig.add_subplot(grid[3, col])
        for weights, name, color, style in zip(data[key], ROUTE_NAMES, ROUTE_COLORS, ROUTE_STYLES):
            ax.plot(time, weights.mean(axis=0), color=color, linestyle=style, linewidth=1.15, label=name)
        finish(ax)
        ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 5), xlabel="Time (s)")
        ax.set_title(title, loc="left", fontweight="bold")
        if col == 0:
            ax.set_ylabel("Mean route weight")
        else:
            ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.32), handlelength=1.7)

    stem = destination / "npbr_controlled_diagnostic"
    fig.savefig(stem.with_suffix(".pdf"), dpi=600)
    fig.savefig(stem.with_suffix(".svg"), dpi=600)
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or args.result_dir
    destination.mkdir(parents=True, exist_ok=True)
    plot_example(args.result_dir, destination)

