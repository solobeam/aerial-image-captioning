"""A spatial CNN encoder and an autoregressive Transformer caption decoder."""

from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .data import BOS, EOS, PAD, UNK, decode


@dataclass(frozen=True)
class Config:
    width: int = 128
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15
    max_words: int = 28


def device_for(name="auto"):
    if name == "auto":
        name = (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    return torch.device(name)


class Captioner(nn.Module):
    def __init__(self, vocab_size, config=Config(), pretrained=False):
        super().__init__()
        self.config = config
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        cnn = mobilenet_v3_small(weights=weights).features
        self.trunk = cnn[:-2].requires_grad_(False)
        self.tail = cnn[-2:]
        d = config.width
        self.project = nn.Sequential(nn.Linear(576, d), nn.LayerNorm(d))
        self.spatial = nn.Parameter(torch.randn(1, 49, d) * 0.02)
        self.token = nn.Embedding(vocab_size, d, padding_idx=PAD)
        nn.init.normal_(self.token.weight, std=0.02)
        self.position = nn.Parameter(torch.randn(1, config.max_words + 1, d) * 0.02)
        block = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.heads,
            dim_feedforward=d * 4,
            activation="gelu",
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(block, config.layers, norm=nn.LayerNorm(d))
        for layer in self.decoder.layers:
            for param in layer.parameters():
                if param.ndim > 1:
                    nn.init.xavier_uniform_(param)
        self.classifier = nn.Linear(d, vocab_size)
        mask = torch.ones(config.max_words + 1, config.max_words + 1, dtype=torch.bool)
        self.register_buffer("future", mask.triu(1), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.trunk.eval()
        # Keep ImageNet BatchNorm statistics fixed, even when tuning CNN weights.
        self.tail.eval()
        return self

    def memory(self, features):
        # [B, 96, 7, 7] -> [B, 49, width]. Each spatial cell is one token.
        grid = self.tail(features).flatten(2).transpose(1, 2)
        return self.project(grid) + self.spatial

    def logits(self, memory, prefix):
        size = prefix.size(1)
        embedded = self.token(prefix) * math.sqrt(self.config.width)
        hidden = self.decoder(
            embedded + self.position[:, :size],
            memory,
            tgt_mask=self.future[:size, :size],
        )
        return self.classifier(hidden)

    def forward(self, images, prefix):
        return self.logits(self.memory(self.trunk(images)), prefix)

    @torch.inference_mode()
    def generate(self, features, vocab):
        """Greedy autoregressive inference from frozen trunk features."""
        self.eval()
        memory = self.memory(features)
        ids = torch.full((len(features), 1), BOS, device=features.device, dtype=torch.long)
        done = torch.zeros(len(features), dtype=torch.bool, device=features.device)
        for _ in range(self.config.max_words):
            scores = self.logits(memory, ids)[:, -1].clone()
            scores[:, [PAD, BOS, UNK]] = -torch.inf
            token = scores.argmax(dim=-1).masked_fill(done, EOS)
            ids = torch.cat((ids, token[:, None]), dim=1)
            done |= token.eq(EOS)
            if done.all():
                break
        return [decode(row, vocab) for row in ids.tolist()]


def load_checkpoint(path: Path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    model = Captioner(len(vocab), Config(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), vocab
