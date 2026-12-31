"""Generate English captions for local aerial images, without downloading a model."""

import argparse
from pathlib import Path

import torch

from .data import PREPROCESS, load_rgb
from .model import device_for, load_checkpoint


DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "captioner.pt"


@torch.inference_mode()
def predict(paths, weights=DEFAULT_WEIGHTS, device="auto"):
    target = device_for(device)
    model, vocab = load_checkpoint(weights, target)
    captions = []
    for start in range(0, len(paths), 32):
        batch = [PREPROCESS(load_rgb(path)) for path in paths[start : start + 32]]
        images = torch.stack(batch).to(target)
        captions.extend(model.generate(model.trunk(images), vocab))
    return captions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()
    try:
        for path, text in zip(
            args.images, predict(args.images, args.weights, args.device), strict=True
        ):
            print(f"{path.name}\t{text}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
