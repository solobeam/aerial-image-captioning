"""CPU-only tests. No network, training run or data download required."""

import json
from pathlib import Path
import unittest

import torch

from captioning.data import (
    BOS,
    EOS,
    PAD,
    UNK,
    Example,
    check_splits,
    decode,
    encode,
    vocabulary,
    words,
)
from captioning.metrics import paired_interval, rouge_l, score, shuffle_control
from captioning.model import Captioner, Config, load_checkpoint
from captioning.predict import predict
from captioning.train import epoch

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


class DataTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(words(" Two,  tennis Courts. "), ["two", "tennis", "courts"])

    def test_train_only_vocab_and_padding(self):
        train = Example("a", b"", ("red plane", "red field"))
        test = Example("b", b"", ("blue plane",))
        vocab = vocabulary([train], min_count=1)
        self.assertNotIn("blue", vocab)
        index, captions = encode([test], vocab, max_words=3)
        self.assertEqual(index.tolist(), [0])
        self.assertEqual(captions[0].tolist(), [BOS, UNK, vocab.index("plane"), EOS, PAD])

    def test_duplicate_pixels_across_splits(self):
        source = (ASSETS / "UCM_101.jpg").read_bytes()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            check_splits(
                train=[Example("a.jpg", source, ("x",))],
                test=[Example("renamed.jpg", source, ("y",))],
            )

    def test_decode_stops_at_eos(self):
        vocab = ["pad", "start", "end", "unk", "river", "trees"]
        self.assertEqual(decode([BOS, 4, EOS, 5, PAD], vocab), "river")


class MetricTests(unittest.TestCase):
    def test_reference_orientation_and_best_match(self):
        candidates = ["one two three four", "five six seven eight"]
        references = [["a", candidates[0]], [candidates[1], "b"]]
        result = score(candidates, references)
        self.assertAlmostEqual(result["bleu4"], 100)
        self.assertAlmostEqual(result["rouge_l"], 100)
        self.assertEqual(shuffle_control(candidates, references, repeats=2)["rouge_l"], 0)

    def test_lcs_is_ordered(self):
        self.assertAlmostEqual(rouge_l("a b c", "c b a"), 1 / 3)
        self.assertEqual(rouge_l("", "x"), 0)

    def test_identical_captions_have_zero_delta(self):
        result = paired_interval(["hello"], ["hello"], [["hello"]], samples=100)
        self.assertEqual(list(result.values()), [0.0, 0.0, 0.0])


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(2)

    def test_future_words_do_not_change_past_logits(self):
        model = Captioner(12, Config(width=32, layers=1)).eval()
        memory = torch.randn(1, 49, 32)
        first = model.logits(memory, torch.tensor([[BOS, 4, 5, 6]]))
        second = model.logits(memory, torch.tensor([[BOS, 4, 7, 8]]))
        torch.testing.assert_close(first[:, :2], second[:, :2])

    def test_finetune_updates_tail_but_keeps_batch_norm_fixed(self):
        model = Captioner(12, Config(width=32, layers=1))
        data = (
            torch.randn(2, 96, 7, 7),
            torch.tensor([0, 1]),
            torch.tensor([[BOS, 5, EOS, PAD], [BOS, 7, 8, EOS]]),
        )
        initial = next(model.tail.parameters()).detach().clone()
        loss = epoch(model, data, 2, torch.optim.AdamW(model.parameters(), lr=1e-3))
        self.assertGreater(loss, 0)
        self.assertFalse(torch.equal(initial, next(model.tail.parameters())))
        self.assertFalse(model.tail.training)
        self.assertTrue(all(not p.requires_grad for p in model.trunk.parameters()))

    def test_shipped_checkpoint_matches_validation_selection(self):
        report = json.loads((ROOT / "reports/training.json").read_text())
        model, vocab = load_checkpoint(ROOT / "weights/captioner.pt", "cpu")
        self.assertEqual(sum(p.numel() for p in model.parameters()), report["parameters"])
        self.assertEqual(len(vocab), report["vocab_size"])
        best = min(report["history"], key=lambda r: r["val_nll"])
        self.assertEqual(report["selected"], best["stage"])
        stored = torch.load(ROOT / "weights/captioner.pt", map_location="cpu", weights_only=True)
        self.assertEqual(stored["record"], best)

    def test_published_examples_are_real_outputs(self):
        rows = (ROOT / "reports/predictions.jsonl").read_text().splitlines()
        records = {r["image"]: r for r in map(json.loads, rows)}
        self.assertEqual(len(records), 210)
        photos = sorted(ASSETS.glob("UCM_*.jpg"))
        self.assertGreaterEqual(len(photos), 3)
        for file, stage in [("captioner.pt", "frozen"), ("tuned.pt", "tuned")]:
            captions = predict(photos, ROOT / "weights" / file, "cpu")
            self.assertListEqual(captions, [records[p.name][stage] for p in photos])


if __name__ == "__main__":
    unittest.main()
