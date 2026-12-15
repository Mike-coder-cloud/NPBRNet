"""Plot paired speech-enhancement effects and a median-effect output example."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import stft


ADAPTIVE = "adaptive_si_snri_db"
PRIOR = "prior_only_si_snri_db"
CONDITIONS = ("all", "colored", "white")
COLORS = ("#165b7d", "#976126", "#65598f")
DISPLAY_KEYS = ("clean", "mixture", "prior_only", "adaptive")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def paired_panel(ax, scores, summaries):
    labels = ("Both noise types", "Colored noise", "White noise")
    for position, condition in enumerate(CONDITIONS[::-1]):
        idx = CONDITIONS.index(condition)
        grouped = defaultdict(list)
        for row in scores:
            if condition in ("all", row["noise_type"]):
                grouped[row["utterance"]].append(float(row[ADAPTIVE]) - float(row[PRIOR]))
        paired = np.array([np.mean(values) for values in grouped.values()])
        # Give identical effect values distinct positions without changing x.
        offsets = np.linspace(-0.14, 0.14, paired.size)
        ax.scatter(np.sort(paired), position + offsets, s=19,
                   color=COLORS[idx], alpha=0.54, linewidths=0,
                   label="Utterance means (n=12)" if idx == 0 else None)
        row = summaries[condition]
        mean = float(row["adaptive_minus_prior_only_db"])
        ci = [float(row[f"adaptive_minus_prior_only_ci_{end}_db"]) for end in ("low", "high")]
        np.testing.assert_allclose(mean, paired.mean(), atol=1e-10)
        ax.errorbar(mean, position + 0.24, xerr=[[mean - ci[0]], [ci[1] - mean]], fmt="D", markersize=3.7,
                    color="#162630", linewidth=1.3, capsize=2, zorder=5,
                    label="Paired mean and 95% CI" if idx == 0 else None)
    ax.axvline(0, color="#657280", linewidth=0.85, linestyle="--")
    ax.set(yticks=[0, 1, 2], yticklabels=labels[::-1], ylim=(-0.45, 2.53),
           xlabel="Additional SI-SNR improvement from adaptive routing (dB)")
    ax.text(0.98, 0.04, "Positive favors full adaptive routing", transform=ax.transAxes,
            ha="right", va="bottom", color="#40515c", fontsize=7)
    ax.set_title("a   Full adaptive routing minus analytic prior only", loc="left", fontweight="bold")


def load_example(result_dir, scores, protocol):
    examples = sorted((row for row in scores if row["noise_type"] == "colored" and row["nominal_snr_db"] == "0"),
                      key=lambda row: float(row[ADAPTIVE]) - float(row[PRIOR]))
    # Select the lower median of the paired differences before looking at the image.
    row = examples[(len(examples) - 1) // 2]
    name = Path(row["utterance"]).stem
    trace = result_dir / "traces" / f"{name}_colored.npz"
    duration = protocol["stage_duration_s"]
    phase = protocol["stage_labels"].index("0 dB")
    with np.load(trace, allow_pickle=False) as raw:
        rate = int(raw["sample_rate"])
        start = round(phase * duration * rate)
        stop = round((phase + 1) * duration * rate)
        signals = [raw[key][start:stop] for key in DISPLAY_KEYS]
    return row, rate, signals


def plot_spectrograms(fig, grid, row, rate, signals):
    frequency, time, _ = stft(signals[0], fs=rate, window="hann", nperseg=640, noverlap=320)
    keep = frequency <= 4000
    powers = [np.abs(stft(signal, fs=rate, window="hann", nperseg=640, noverlap=320)[2][keep])**2
              for signal in signals]
    ref = max(float(spectrum.max()) for spectrum in powers)
    if ref <= 0:
        raise ValueError("Common display reference must be positive")
    display_db = [10 * np.log10(np.maximum(power / ref, 1e-6)) for power in powers]
    prior = float(row[PRIOR])
    adaptive = float(row[ADAPTIVE])
    titles = ("b   Clean reference", "c   Noisy input",
              f"d   Prior only ({prior:+.2f} dB SI-SNRi)", f"e   Full routing ({adaptive:+.2f} dB SI-SNRi)")
    for index, (title, spectrum) in enumerate(zip(titles, display_db)):
        grid_row, col = divmod(index, 2)
        ax = fig.add_subplot(grid[grid_row + 1, col])
        image = ax.pcolormesh(time, frequency[keep] / 1000, spectrum, shading="nearest",
                              cmap="magma", vmin=-60, vmax=0, rasterized=True)
        ax.set(xlim=(0, time[-1]), ylim=(0, 4), xticks=[0, 0.3, 0.6, 0.9, 1.2], yticks=[0, 2, 4])
        ax.set_title(title, loc="left", fontweight="bold")
        if col == 0:
            ax.set_ylabel("Frequency (kHz)")
        if grid_row == 1:
            ax.set_xlabel("Time within the 0 dB segment (s)")
    axis = fig.add_subplot(grid[1:, 2])
    fig.colorbar(image, cax=axis, ticks=[-60, -40, -20, 0], label="STFT power (dB, common reference)")


def make_figure(result_dir, destination):
    protocol = json.loads((result_dir / "run.json").read_text(encoding="utf-8"))
    scores = read_csv(result_dir / "paired_si_snri.csv")
    summaries = {row["noise_type"]: row for row in read_csv(result_dir / "enhancement_summary.csv")
                 if row["nominal_snr_db"] == "all"}
    row, rate, signals = load_example(result_dir, scores, protocol)
    destination.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.7, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    })
    fig = plt.figure(figsize=(7.2, 5.8))
    grid = fig.add_gridspec(3, 3, left=0.135, right=0.93, top=0.880, bottom=0.105,
                           wspace=0.24, hspace=0.55, width_ratios=(1, 1, 0.045),
                           height_ratios=(1.2, 1, 1))
    pairs = fig.add_subplot(grid[0, :2])
    paired_panel(pairs, scores, summaries)
    handles, labels = pairs.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.984), ncol=2, fontsize=7)
    plot_spectrograms(fig, grid, row, rate, signals)
    for suffix, dpi in (("pdf", 600), ("svg", 600), ("png", 300)):
        fig.savefig(destination / f"npbr_routing_effect.{suffix}", dpi=dpi)
    plt.close(fig)

    notes = dict(
        main_panel="One point per utterance averaged over speech-containing phases. Colored and white are repeated conditions.",
        effect="Full adaptive routing minus analytic prior only. Positive favors the full router.",
        interval=protocol["bootstrap"],
        example_selection="Lower median of paired differences among the 12 colored noise trials at nominal 0 dB SNR.",
        example=row,
        time_scope="Only the nominal 0 dB phase is shown (2.4–3.6 s of the original trace).",
        display="Common maximum STFT power across all four outputs and the 0–4 kHz display, without gain normalization. The display floor is -60 dB.",
    )
    (destination / "effect_figure_data.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    make_figure(args.result_dir, args.output_dir)

