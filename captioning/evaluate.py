"""Evaluate the preselected checkpoints and a nearest-neighbour baseline."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import normalize

from .data import REVISION, SIZES, check_splits, read_split
from .metrics import score, paired_interval, shuffle_control
from .model import device_for, load_checkpoint
from .train import cache_features


@torch.inference_mode()
def pooled(model, features):
    vectors = [model.tail(batch).mean((2, 3)) for batch in features.split(64)]
    return normalize(torch.cat(vectors))


@torch.inference_mode()
def nearest(model, train_features, test_features, train):
    similarities = pooled(model, test_features) @ pooled(model, train_features).T
    return [train[i].references[0] for i in similarities.argmax(dim=1).tolist()]


def generate(model, features, vocab):
    return [text for batch in features.split(64) for text in model.generate(batch, vocab)]


def evaluate(run, data_dir, device, bundled=False):
    root = Path(__file__).resolve().parents[1]
    source = root / "reports" if bundled else run
    frozen_path = root / "weights/captioner.pt" if bundled else run / "frozen.pt"
    tuned_path = root / "weights/tuned.pt" if bundled else run / "tuned.pt"
    training = json.loads((source / "training.json").read_text())
    run.mkdir(parents=True, exist_ok=True)
    selected = training["selected"]
    if training["revision"] != REVISION:
        raise ValueError("Dataset revision differs from training")
    rows = {name: read_split(name, data_dir) for name in SIZES}
    check_splits(**rows)
    train, test = rows["train"], rows["test"]
    refs = [row.references for row in test]
    train_text = {text for row in train for text in row.references}

    base, vocab = load_checkpoint(frozen_path, device)
    test_x = cache_features(base, test, device)
    train_x = cache_features(base, train, device)
    guesses = {
        "nearest": nearest(base, train_x, test_x, train),
        "frozen": generate(base, test_x, vocab),
    }
    tuned, tuned_vocab = load_checkpoint(tuned_path, device)
    if any(
        not torch.equal(p, q)
        for p, q in zip(base.trunk.parameters(), tuned.trunk.parameters(), strict=True)
    ):
        raise ValueError("Checkpoints must share the same frozen trunk")
    if tuned_vocab != vocab:
        raise ValueError("Vocabulary mismatch between stages")
    guesses["tuned"] = generate(tuned, test_x, vocab)

    results = {name: score(texts, refs) for name, texts in guesses.items()}
    for name, texts in guesses.items():
        results[name]["seen_in_train"] = sum(text in train_text for text in texts)
    results["shuffled"] = shuffle_control(guesses[selected], refs)
    summary = {
        "selected": selected,
        "split_sizes": {key: len(part) for key, part in rows.items()},
        "unique_train_captions": len(train_text),
        "test_refs_also_in_train": sum(ref in train_text for group in refs for ref in group),
        "test_images_with_seen_reference": sum(
            any(ref in train_text for ref in group) for group in refs
        ),
        "test_images": len(test),
        "metrics": results,
        "paired_rouge_l_vs_nearest": paired_interval(guesses["nearest"], guesses[selected], refs),
        "paired_rouge_l_tuned_minus_frozen": paired_interval(
            guesses["frozen"], guesses["tuned"], refs
        ),
    }
    with (run / "predictions.jsonl").open("w") as stream:
        for i, example in enumerate(test):
            item = {"image": example.name, **{name: preds[i] for name, preds in guesses.items()}}
            stream.write(json.dumps(item) + "\n")
    report = json.dumps(summary, indent=2)
    (run / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run", type=Path, help="Run directory for checkpoints or output metrics")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument(
        "--bundled", action="store_true", help="Evaluate both shipped checkpoints without training"
    )
    args = parser.parse_args()
    run = args.run or Path("runs/check" if args.bundled else "runs/ucm")
    evaluate(run, args.data_dir, device_for(args.device), args.bundled)
