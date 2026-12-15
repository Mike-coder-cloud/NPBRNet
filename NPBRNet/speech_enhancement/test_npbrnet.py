"""Check NPBRNet output shapes, optionally with a trained checkpoint."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from models.npbrnet import NPBRNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=Path(__file__).parent / 'config/inference/NPBRNet.yaml')
    parser.add_argument('--ckpt_path', type=Path)
    args = parser.parse_args()
    config = SimpleNamespace(**yaml.safe_load(args.config.read_text(encoding='utf-8')))
    model = NPBRNet(config).eval()
    if args.ckpt_path:
        checkpoint = torch.load(args.ckpt_path, map_location='cpu', weights_only=True)
        state = checkpoint.get('model', checkpoint)
        state = {key[7:] if key.startswith('module.') else key: value for key, value in state.items()}
        model.load_state_dict(state, strict=True)

    waveform = torch.randn(1, config.sampling_rate)
    with torch.no_grad():
        spectrum, enhanced, mask = model(waveform)[:3]
    assert enhanced.shape == waveform.shape and torch.isfinite(enhanced).all()
    print('NPBRNet spectrum:', spectrum.shape, 'waveform:', enhanced.shape, 'mask:', mask.shape)


if __name__ == '__main__':
    main()
