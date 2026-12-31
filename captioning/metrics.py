"""Multi-reference metrics for already tokenized lower-case English captions."""

import random

from sacrebleu.metrics import BLEU


def rouge_l(candidate, reference):
    """F1 of the longest common subsequence of words."""
    x, y = candidate.split(), reference.split()
    if not x or not y:
        return 0.0
    prev = [0] * (len(y) + 1)
    for word in x:
        row = [0]
        for j, other in enumerate(y, 1):
            row.append(prev[j - 1] + 1 if word == other else max(prev[j], row[-1]))
        prev = row
    return 2 * prev[-1] / (len(x) + len(y))


def best_scores(predictions, references):
    return [
        max(rouge_l(p, ref) for ref in refs)
        for p, refs in zip(predictions, references, strict=True)
    ]


def score(predictions, references):
    if not predictions or len(predictions) != len(references) or any(not r for r in references):
        raise ValueError("Provide one prediction and at least one reference per image")
    # SacreBLEU expects one stream per reference, not one row per image.
    streams = [list(stream) for stream in zip(*references, strict=True)]
    bleu = BLEU(tokenize="none", smooth_method="exp", force=True)
    return {
        "bleu4": bleu.corpus_score(predictions, streams).score,
        "rouge_l": 100 * sum(best_scores(predictions, references)) / len(predictions),
        "unique_captions": len(set(predictions)),
    }


def shuffle_control(predictions, references, seed=42, repeats=30):
    """Break every pairing by rotating a fresh random ordering of the image IDs."""
    if len(predictions) < 2:
        raise ValueError("Shuffling needs at least two images")
    rng = random.Random(seed)
    order = list(range(len(predictions)))
    scores = []
    for _ in range(repeats):
        rng.shuffle(order)
        shifted = [""] * len(order)
        for i, index in enumerate(order):
            shifted[index] = predictions[order[i - 1]]
        scores.append(score(shifted, references))
    return {k: sum(row[k] for row in scores) / repeats for k in ("bleu4", "rouge_l")}


def paired_interval(baseline, candidate, references, seed=42, samples=5000):
    """Percentile bootstrap of paired ROUGE-L differences, sampling whole images."""
    left, right = (best_scores(p, references) for p in (baseline, candidate))
    delta = [100 * (b - a) for a, b in zip(left, right, strict=True)]
    rng = random.Random(seed)
    n = len(delta)
    draws = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(samples))
    return {
        "delta": sum(delta) / n,
        "lower": draws[int(samples * 0.025)],
        "upper": draws[int(samples * 0.975)],
    }
