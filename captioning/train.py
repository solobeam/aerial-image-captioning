"""Train the decoder, then fine-tune it jointly with the last CNN blocks."""

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import PAD, REVISION, Photos, check_splits, encode, read_split, vocabulary
from .model import Captioner, Config, device_for


@torch.no_grad()
def cache_features(model, rows, device):
    model.eval()
    loader = DataLoader(Photos(rows), batch_size=64, shuffle=False)
    return torch.cat([model.trunk(images.to(device)) for images in loader])


def prepare(model, rows, vocab, device):
    index, tokens = encode(rows, vocab, model.config.max_words)
    return cache_features(model, rows, device), index.to(device), tokens.to(device)


def epoch(model, data, batch_size, optimizer=None):
    """Report cross-entropy per non-padding target token, including EOS."""
    training = optimizer is not None
    model.train(training)
    features, indices, captions = data
    order = torch.randperm(len(indices)) if training else torch.arange(len(indices))
    loss_total = torch.zeros((), device=features.device)
    token_total = torch.zeros_like(loss_total)
    with torch.set_grad_enabled(training):
        for batch in order.to(features.device).split(batch_size):
            ids = captions[batch]
            target = ids[:, 1:].contiguous()
            memory = model.memory(features[indices[batch]])
            logits = model.logits(memory, ids[:, :-1])
            loss = F.cross_entropy(
                logits.flatten(0, 1), target.flatten(), ignore_index=PAD, reduction="sum"
            )
            count = target.ne(PAD).sum()
            if training:
                optimizer.zero_grad(set_to_none=True)
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_total += loss.detach()
            token_total += count
    score = (loss_total / token_total).item()
    if not math.isfinite(score):
        raise FloatingPointError("Non-finite loss")
    return score


def save(path, model, vocab, record):
    state = {
        "config": asdict(model.config),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "vocab": vocab,
        "record": record,
        "dataset_revision": REVISION,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = device_for(args.device)
    output = args.run
    output.mkdir(parents=True, exist_ok=True)
    train_rows = read_split("train", args.data_dir)
    val_rows = read_split("validation", args.data_dir)
    check_splits(train=train_rows, validation=val_rows)
    vocab = vocabulary(train_rows)
    model = Captioner(len(vocab), Config(), pretrained=True).to(device)
    print(f"{device} | {len(vocab)} tokens | caching frozen image features", flush=True)
    train_data = prepare(model, train_rows, vocab, device)
    val_data = prepare(model, val_rows, vocab, device)
    history, best = [], {}
    for stage, steps, lr in [("frozen", args.epochs, 0.0015), ("tuned", args.tune_epochs, 0.00035)]:
        if stage == "tuned":
            checkpoint = torch.load(output / "frozen.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model"])
        model.tail.requires_grad_(stage == "tuned")
        decoder = [
            v for k, v in model.named_parameters() if v.requires_grad and not k.startswith("tail.")
        ]
        groups = [{"params": decoder, "lr": lr}]
        if stage == "tuned":
            groups.append({"params": model.tail.parameters(), "lr": 0.00008})
        optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps, eta_min=0.00002
        )
        best_loss = float("inf")
        for i in range(1, steps + 1):
            train_nll = epoch(model, train_data, args.batch_size, optimizer)
            val_nll = epoch(model, val_data, args.batch_size)
            row = {
                "stage": stage,
                "epoch": i,
                "train_nll": train_nll,
                "val_nll": val_nll,
                "decoder_lr": optimizer.param_groups[0]["lr"],
                "cnn_lr": optimizer.param_groups[1]["lr"] if stage == "tuned" else 0,
            }
            history.append(row)
            if val_nll < best_loss:
                best_loss = val_nll
                best[stage] = row
                save(output / f"{stage}.pt", model, vocab, row)
            print(f"{stage} {i:02} | train {train_nll:.4f} | val {val_nll:.4f}", flush=True)
            schedule.step()
    selected = min(best, key=lambda stage: best[stage]["val_nll"])
    report = {
        "revision": REVISION,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "device": str(device),
        "torch": str(torch.__version__),
        "vocab_size": len(vocab),
        "parameters": sum(p.numel() for p in model.parameters()),
        "selected": selected,
        "best": best,
        "history": history,
    }
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Selected {selected}.pt using validation loss.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Local directory with three Parquet files")
    parser.add_argument("--run", type=Path, default=Path("runs/ucm"))
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--tune-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if min(args.epochs, args.tune_epochs, args.batch_size) <= 0:
        parser.error("Both stage lengths and batch size must be positive.")
    train(args)
