"""Evaluate inference-time sensitivity to NPBR noise-PSD smoothing."""
import argparse
import csv
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from pesq import pesq
from pystoi import stoi

COEFFICIENTS = ((0.80, 0.98), (0.70, 0.98), (0.90, 0.98), (0.80, 0.95), (0.80, 0.99))


def read_pairs(manifest, audio_root, sample_rate):
    from dataloder.dataloader import audio_norm

    groups = defaultdict(list)
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        noisy_path, clean_path = (audio_root / name for name in line.split())
        noisy, noisy_rate = sf.read(str(noisy_path))
        clean, clean_rate = sf.read(str(clean_path))
        if noisy_rate != sample_rate or clean_rate != sample_rate:
            raise ValueError("Expected {} Hz paired audio: {}".format(sample_rate, noisy_path))
        if noisy.ndim != 1 or noisy.shape != clean.shape:
            raise ValueError("Expected aligned mono audio: {}".format(noisy_path))
        normalized, scale = audio_norm(noisy)
        groups[noisy.size].append((noisy_path.name, normalized.astype(np.float32), scale, clean))
    if not groups:
        raise ValueError("The paired-audio manifest is empty")
    return groups


def score(clean, enhanced, sample_rate):
    return pesq(sample_rate, clean, enhanced, "wb"), stoi(
        clean, enhanced, sample_rate, extended=False
    )


def record_scores(pending, scores, writer, alpha_n, alpha_s):
    name, result = pending.popleft()
    values = result.result()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite metrics for {}".format(name))
    scores.append(values)
    writer.writerow((alpha_n, alpha_s, name, *values))


def main():
    import torch
    import yaml
    from models.npbrnet import NPBRNet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--audio-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--metric-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    if options.batch_size < 1 or options.metric_workers < 1:
        parser.error("--batch-size and --metric-workers must be positive")

    torch.set_num_threads(2)
    config = SimpleNamespace(**yaml.safe_load(options.config.read_text(encoding="utf-8")))
    model = NPBRNet(config)
    checkpoint = torch.load(options.checkpoint, map_location="cpu", weights_only=True)
    state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in checkpoint.get("model", checkpoint).items()
    }
    model.load_state_dict(state, strict=True)
    model.to(options.device).eval()
    estimator = model.auditory_analyzer.noise_psd_estimator
    groups = read_pairs(options.manifest, options.audio_root, config.sampling_rate)
    clip_count = sum(map(len, groups.values()))
    print("Scoring {} clips for each of {} settings".format(clip_count, len(COEFFICIENTS)), flush=True)

    comparisons = []
    options.output_dir.mkdir(parents=True, exist_ok=False)
    with (options.output_dir / "per_utterance.csv").open("w", newline="") as handle, \
            ProcessPoolExecutor(max_workers=options.metric_workers) as pool:
        writer = csv.writer(handle)
        writer.writerow(["alpha_n", "alpha_s", "utterance", "pesq_wb", "stoi"])
        with torch.inference_mode():
            first_pair = next(iter(groups.values()))[0]
            sample = torch.as_tensor(first_pair[1], device=options.device).unsqueeze(0)
            stacked = torch.cat((sample, sample))
            torch.testing.assert_close(
                model(stacked)[1][0], model.inference(sample), atol=1e-4, rtol=2e-4
            )
            for alpha_n, alpha_s in COEFFICIENTS:
                estimator.alpha_noise = alpha_n
                estimator.alpha_speech = alpha_s
                scores = []
                pending = deque()
                for pairs in groups.values():
                    for start in range(0, len(pairs), options.batch_size):
                        batch = pairs[start:start + options.batch_size]
                        inputs = torch.as_tensor(
                            np.stack([pair[1] for pair in batch]), device=options.device
                        )
                        outputs = model(inputs)[1].cpu().numpy()
                        for (name, _, scale, clean), output in zip(batch, outputs):
                            pending.append((name, pool.submit(
                                score, clean, output * scale, config.sampling_rate
                            )))
                            if len(pending) >= 3 * options.metric_workers:
                                record_scores(pending, scores, writer, alpha_n, alpha_s)
                while pending:
                    record_scores(pending, scores, writer, alpha_n, alpha_s)
                handle.flush()
                mean_pesq, mean_stoi = np.mean(scores, axis=0)
                comparisons.append((alpha_n, alpha_s, clip_count, mean_pesq, mean_stoi))
                print(
                    "{:.2f} / {:.2f}: PESQ {:.4f}; STOI {:.5f}".format(
                        alpha_n, alpha_s, mean_pesq, mean_stoi
                    ),
                    flush=True,
                )

    with (options.output_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["alpha_n", "alpha_s", "n_clips", "mean_pesq_wb", "mean_stoi"])
        writer.writerows(comparisons)


if __name__ == "__main__":
    main()
