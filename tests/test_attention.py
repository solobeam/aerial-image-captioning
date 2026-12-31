"""Check word alignment and spatial weights on the bundled CPU checkpoints."""

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from captioning.attention import plot_attention, trace_attention
from captioning.data import BOS, EOS, PREPROCESS, load_rgb
from captioning.model import Captioner, Config, load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.image = load_rgb(ROOT / "assets/UCM_1618.jpg")
        cls.model, cls.vocab = load_checkpoint(ROOT / "weights/captioner.pt", "cpu")

    def test_both_checkpoints_reproduce_every_bundled_caption(self):
        rows = (ROOT / "reports/predictions.jsonl").read_text().splitlines()
        predictions = {row["image"]: row for row in map(json.loads, rows)}
        for filename, variant in [("captioner.pt", "frozen"), ("tuned.pt", "tuned")]:
            model, vocab = load_checkpoint(ROOT / "weights" / filename, "cpu")
            for path in (ROOT / "assets").glob("UCM_*.jpg"):
                with self.subTest(model=variant, image=path.name):
                    words, maps = trace_attention(model, vocab, load_rgb(path))
                    self.assertEqual(" ".join(words), predictions[path.name][variant])
                    self.assertEqual(maps.shape, (len(words), 4, 7, 7))
                    self.assertTrue((maps >= 0).all())
                    torch.testing.assert_close(maps.sum((-2, -1)), torch.ones(len(words), 4))

    @torch.inference_mode()
    def test_steps_match_independent_causal_forward_pass(self):
        # A full pass over BOS + words[:-1] should yield the same query per word
        # as incremental generation, including repeated occurrences of "a".
        for index in (0, 1):
            words, maps = trace_attention(self.model, self.vocab, self.image, layer=index)
            ids = [BOS] + [self.vocab.index(word) for word in words[:-1]]
            attention = self.model.decoder.layers[index].multihead_attn
            inputs = []
            with attention.register_forward_pre_hook(lambda module, args: inputs.append(args)):
                self.model(PREPROCESS(self.image)[None], torch.tensor([ids]))
            _, reference = attention(*inputs[0], need_weights=True, average_attn_weights=False)
            torch.testing.assert_close(maps.flatten(2), reference[0].transpose(0, 1))
            self.assertFalse(torch.equal(maps[0], maps[4]))

    def test_eos_and_generation_limit(self):
        model = Captioner(5, Config(width=32, layers=1, max_words=3))
        vocab = ["pad", "start", "end", "unknown", "tree"]
        with torch.no_grad():
            model.classifier.weight.zero_()
            model.classifier.bias.zero_()
            model.classifier.bias[4] = 1
        words, maps = trace_attention(model, vocab, self.image)
        self.assertEqual(words, ["tree"] * 3)
        self.assertEqual(len(maps), 3)
        with torch.no_grad():
            model.classifier.bias[EOS] = 2
        words, maps = trace_attention(model, vocab, self.image)
        self.assertEqual(words, [])
        self.assertEqual(maps.shape, (0, 4, 7, 7))
        self.assertTrue(model.training)

    def test_failure_removes_hook_and_restores_mode(self):
        model = Captioner(5, Config(width=32, layers=1))
        attention = model.decoder.layers[0].multihead_attn
        with patch.object(model, "generate", side_effect=RuntimeError("test")):
            with self.assertRaisesRegex(RuntimeError, "test"):
                trace_attention(model, self.vocab[:5], self.image)
        self.assertFalse(attention._forward_hooks)
        self.assertTrue(model.training)

    def test_plot_uses_true_peak_and_shared_scale(self):
        os.environ.setdefault("MPLBACKEND", "Agg")
        from matplotlib import pyplot as plt

        words, maps = trace_attention(self.model, self.vocab, self.image)
        fig = plot_attention(self.image, words, maps)
        self.addCleanup(plt.close, fig)
        axes = fig.axes[1:-1]  # exclude input photo and colorbar
        self.assertEqual(len(axes), len(words))
        for ax, field in zip(axes, maps.mean(1), strict=True):
            self.assertIs(ax.images[1].norm, axes[0].images[1].norm)
            row, col = divmod(int(field.argmax()), 7)
            self.assertEqual(ax.patches[-1].get_xy(), (col, row))
        detail = plot_attention(self.image, words, maps, head=2, step=4)
        self.addCleanup(plt.close, detail)
        plotted = detail.axes[1].images[1].get_array()
        torch.testing.assert_close(torch.tensor(plotted), maps[3, 2])
        with self.assertRaisesRegex(ValueError, "step"):
            plot_attention(self.image, words, maps, step=0)
