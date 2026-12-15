"""Evaluate NPBR routing and acoustic diagnostics with a frozen checkpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy
import soundfile as sf
import torch
import yaml

from compare_npbr_routing import uniform_routes
from evaluate_long_streaming import si_snr
from models.npbrnet import NPBRNet
from visualize_npbr_routing import DURATION, STAGES, analyze, make_mixture


MODES = ("adaptive", "prior_only", "uniform")
NOISES = ("colored", "white")
ROUTES = ("speech", "overlap", "noise")
PHASES = STAGES + (("Speech only", None),)
EPS = 1e-8
BOOTSTRAP_SEED = 8219
NOISE_SEED = 6177
BOOTSTRAP_REPEATS = 10000


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_clips(previous, clean_dir):
    with previous.open(encoding="utf-8", newline="") as handle:
        previous_rows = list(csv.DictReader(handle))
    names = list(dict.fromkeys(row["utterance"] for row in previous_rows))
    if not names or any(Path(name).name != name or Path(name).suffix != ".wav" for name in names):
        raise ValueError("Expected a nonempty manifest of WAV basenames")
    missing = [name for name in names if not (clean_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing clean utterances: " + ", ".join(missing))
    return names, {(row["utterance"], int(row["nominal_snr_db"])): row for row in previous_rows}


def load_model(config_path, checkpoint_path):
    config = SimpleNamespace(**yaml.safe_load(config_path.read_text(encoding="utf-8")))
    model = NPBRNet(config).eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = {k[7:] if k.startswith("module.") else k: v for k, v in checkpoint["model"].items()}
    model.load_state_dict(state, strict=True)
    return model, int(config.sampling_rate)


def signals_for_trial(clip, rate, noise_kind, seed):
    clean, noise, _ = make_mixture(clip, rate)
    length = round(DURATION * rate)
    if noise_kind == "white":
        # Match its RMS to the colored noise before the final gain step.
        rng = np.random.default_rng(seed)
        white = rng.standard_normal(clean.size).astype(np.float32)
        white *= np.sqrt(np.mean(noise[: -length] ** 2) / np.mean(white[: -length] ** 2))
        white[-length:] *= 2
        for i, (_, snr) in enumerate(STAGES):
            if snr is not None:
                sl = slice(i * length, (i + 1) * length)
                gain = np.linalg.norm(white[sl]) * 10 ** (snr / 20) / np.linalg.norm(clean[sl])
                clean[sl] *= gain
        noise = white
    # Append the same active excerpt with zero noise. Earlier phases match the old protocol.
    clean = np.concatenate((clean, clean[length : 2 * length]))
    noise = np.pad(noise, (0, length))
    return clean, noise, clean + noise


def disable_residual(features):
    return features.new_zeros((features.size(0), len(ROUTES), *features.shape[2:]))


def evaluate_modes(model, signals):
    analyzer = model.auditory_analyzer
    waveform = torch.as_tensor(signals[2]).unsqueeze(0)
    outputs = {"adaptive": model.inference(waveform).cpu().numpy()}
    adaptive = analyze(model, *signals)
    with patch.object(analyzer.router.residual_router, "forward", disable_residual):
        outputs["prior_only"] = model.inference(waveform).cpu().numpy()
        prior = analyze(model, *signals)
    with patch.object(analyzer.router, "forward", uniform_routes):
        outputs["uniform"] = model.inference(waveform).cpu().numpy()
    if any(x.shape != signals[2].shape or not np.isfinite(x).all() for x in outputs.values()):
        raise ValueError("Invalid enhanced waveform")
    np.testing.assert_array_equal(adaptive[1], prior[1])
    np.testing.assert_array_equal(adaptive[3], prior[3])
    return outputs, adaptive, prior[-1]


def segment_scores(name, noise_kind, signals, outputs, rate):
    clean, noise, mixture = signals
    length = round(rate * DURATION)
    rows = []
    for i, (stage, snr) in enumerate(PHASES):
        sl = slice(i * length, (i + 1) * length)
        row = dict(utterance=name, noise_type=noise_kind, stage=stage, nominal_snr_db=snr)
        speech = clean[sl]
        if snr is not None:
            noisy_score = si_snr(speech, mixture[sl])
            row["mixture_si_snr_db"] = noisy_score
            for mode, wave in outputs.items():
                row[f"{mode}_si_snri_db"] = si_snr(speech, wave[sl]) - noisy_score
            rows.append(row)
    return rows


def acoustic_diagnostics(name, noise_kind, signals, outputs, estimates, prior, frames, rate):
    reference_ratio, posterior, reference_psd, estimated_psd, weights = estimates
    rows = []
    length = round(rate * DURATION)
    for i, (stage, snr) in enumerate(PHASES):
        # Skip 200 ms after each switch for these steady-segment means.
        selected = (frames >= i * DURATION + 0.2) & (frames < (i + 1) * DURATION)
        sl = slice(i * length + round(0.2 * rate), (i + 1) * length)
        row = dict(utterance=name, noise_type=noise_kind, stage=stage, nominal_snr_db=snr)
        row["reference_noise_ratio"] = float(reference_ratio[:, selected].mean())
        row["estimated_posterior"] = float(posterior[:, selected].mean())
        row["posterior_mae"] = float(np.abs(posterior[:, selected] - reference_ratio[:, selected]).mean())
        ref_power = float(reference_psd[:, selected].mean())
        est_power = float(estimated_psd[:, selected].mean())
        row["reference_noise_power_db"] = 10 * np.log10(max(ref_power, EPS))
        row["estimated_noise_psd_db"] = 10 * np.log10(max(est_power, EPS))
        row["psd_bias_db"] = row["estimated_noise_psd_db"] - row["reference_noise_power_db"] if np.any(signals[1][sl]) else None
        for route_index, route in enumerate(ROUTES):
            row[f"adaptive_{route}"] = float(weights[route_index][:, selected].mean())
            row[f"prior_only_{route}"] = float(prior[route_index][:, selected].mean())
        mixture_power = float(np.mean(signals[2][sl].astype(np.float64) ** 2))
        for mode, audio in outputs.items():
            output_power = float(np.mean(audio[sl].astype(np.float64) ** 2))
            row[f"{mode}_output_minus_input_db"] = 10 * np.log10(max(output_power, EPS) / max(mixture_power, EPS))
        rows.append(row)
    return rows


def summarise_enhancement(rows, names):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = {}
    for idx, name in enumerate(names):
        groups.setdefault(name.split("_")[0], []).append(idx)
    # Keep each observed speaker's sample size fixed and pair complete utterances.
    draws = np.concatenate([
        rng.choice(indices, size=(BOOTSTRAP_REPEATS, len(indices)), replace=True)
        for indices in groups.values()
    ], axis=1)
    summaries = []
    for noise in ("all", *NOISES):
        for snr in ("all", 10, 0, -10):
            selected = [r for r in rows if noise in ("all", r["noise_type"]) and snr in ("all", r["nominal_snr_db"])]
            by_name = {name: [r for r in selected if r["utterance"] == name] for name in names}
            score = {
                mode: np.array([np.mean([r[f"{mode}_si_snri_db"] for r in by_name[name]]) for name in names])
                for mode in MODES
            }
            record = dict(noise_type=noise, nominal_snr_db=snr, utterances=len(names), segments=len(selected))
            for mode in MODES:
                record[f"{mode}_si_snri_db"] = float(score[mode].mean())
            for first, second in (("adaptive", "uniform"), ("adaptive", "prior_only"), ("prior_only", "uniform")):
                paired = score[first] - score[second]
                low, high = np.percentile(paired[draws].mean(axis=1), [2.5, 97.5])
                prefix = f"{first}_minus_{second}"
                record[f"{prefix}_db"] = float(paired.mean())
                record[f"{prefix}_ci_low_db"] = float(low)
                record[f"{prefix}_ci_high_db"] = float(high)
                record[f"{prefix}_utterances_positive"] = int(np.count_nonzero(paired > 0))
            summaries.append(record)
    return summaries


def summarise_diagnostics(rows):
    summaries = []
    for noise in ("all", *NOISES):
        for stage, snr in PHASES:
            selected = [r for r in rows if noise in ("all", r["noise_type"]) and r["stage"] == stage]
            record = dict(noise_type=noise, stage=stage, nominal_snr_db=snr, trials=len(selected))
            for key in selected[0]:
                if key in ("utterance", "noise_type", "stage", "nominal_snr_db"):
                    continue
                values = [r[key] for r in selected if r[key] is not None]
                record[key] = float(np.mean(values)) if values else None
            summaries.append(record)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "checkpoint", "clean-dir", "previous", "output-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    names, old_scores = load_clips(args.previous, args.clean_dir)
    model, rate = load_model(args.config, args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    arrays_dir = args.output_dir / "traces"
    arrays_dir.mkdir()
    scores, diagnostics = [], []
    with torch.inference_mode():
        for i, name in enumerate(names):
            for noise_kind in NOISES:
                seed = NOISE_SEED + i
                signals = signals_for_trial(args.clean_dir / name, rate, noise_kind, seed)
                outputs, estimates, prior = evaluate_modes(model, signals)
                frame_count = estimates[0].shape[-1]
                frames = (np.arange(frame_count) * model.win_inc + (model.win_len - model.win_inc - 1) / 2) / rate
                scores.extend(segment_scores(name, noise_kind, signals, outputs, rate))
                diagnostics.extend(acoustic_diagnostics(name, noise_kind, signals, outputs, estimates, prior, frames, rate))
                np.savez_compressed(
                    arrays_dir / f"{Path(name).stem}_{noise_kind}.npz",
                    sample_rate=rate, clean=signals[0], noise=signals[1], mixture=signals[2], time_sec=frames,
                    reference_noise_ratio=estimates[0], estimated_posterior=estimates[1],
                    reference_noise_power=estimates[2], estimated_noise_psd=estimates[3],
                    adaptive_weights=estimates[4], prior_only_weights=prior, **outputs,
                )
            print(f"{i+1}/{len(names)}: {name} (colored and white)", flush=True)

    comparison = {
        mode: float(max(
            abs(r[f"{mode}_si_snri_db"] - float(old_scores[(r["utterance"], r["nominal_snr_db"])][f"{mode}_si_snri_db"]))
            for r in scores if r["noise_type"] == "colored"
        ))
        for mode in ("adaptive", "uniform")
    }
    summary = summarise_enhancement(scores, names)
    write_csv(args.output_dir / "paired_si_snri.csv", scores)
    write_csv(args.output_dir / "enhancement_summary.csv", summary)
    write_csv(args.output_dir / "stage_diagnostics.csv", diagnostics)
    write_csv(args.output_dir / "diagnostic_summary.csv", summarise_diagnostics(diagnostics))
    metadata = dict(
        checkpoint=args.checkpoint.name,
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        clean_utterances=names, example_trace=f"traces/{Path(names[0]).stem}_colored.npz",
        sample_rate=rate, stage_duration_s=DURATION, stage_labels=[x[0] for x in PHASES],
        training_control="Same trained weights. Inference-only routing interventions.",
        modes={"adaptive": "Original router", "prior_only": "Zero residual logits before softmax",
               "uniform": "All ERB routing weights fixed to one third"},
        colored_noise="Reused filtered-noise construction with seed 777 shared across utterances.",
        white_noise_seed_base=NOISE_SEED,
        speech_only="Same excerpt as +10 dB segment with additive noise set to zero.",
        noise_step_db="Doubled noise amplitude (6.02 dB), matching the previous protocol.",
        enhancement_window="Entire 1.2 s speech-containing segments.",
        diagnostic_window="First 0.2 s excluded from each stage mean. Raw traces contain all frames.",
        psd_bias="Difference between dB of mean estimated and reference linear power, undefined for speech-only stage.",
        bootstrap=dict(seed=BOOTSTRAP_SEED, repeats=BOOTSTRAP_REPEATS, level=0.95,
                       unit="Paired utterance, stratified within the two observed speakers. Conditional on these speakers and tested noises."),
        max_abs_delta_from_previous_colored_run_db=comparison,
        versions=dict(torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__, soundfile=sf.__version__),
    )
    (args.output_dir / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary[0], indent=2), flush=True)
    print("Maximum discrepancy from earlier colored-waveform run, dB:", comparison, flush=True)


if __name__ == "__main__":
    main()

