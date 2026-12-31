"""UCM-Captions: one image per row, five references per image."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

DATASET = "caglarmert/UCM-captions"
REVISION = "393e3704f8b004c6878407280e24e3e09632005b"
SIZES = {"train": 1680, "validation": 210, "test": 210}
PAD, BOS, EOS, UNK = range(4)
SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>"]
PREPROCESS = Compose(
    [
        Resize((224, 224), antialias=True),
        ToTensor(),
        Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def load_rgb(source) -> Image.Image:
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@dataclass(frozen=True)
class Example:
    name: str
    jpeg: bytes
    references: tuple[str, ...]

    def image(self) -> Image.Image:
        return load_rgb(BytesIO(self.jpeg))


class Photos(Dataset):
    def __init__(self, examples):
        self.examples = examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return PREPROCESS(self.examples[index].image())


def read_split(split: str, data_dir: Path | None = None) -> list[Example]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if split not in SIZES:
        raise ValueError(f"Unknown split: {split}")
    filename = f"{split}-00000-of-00001.parquet"
    path = (
        data_dir / filename
        if data_dir
        else hf_hub_download(DATASET, f"data/{filename}", repo_type="dataset", revision=REVISION)
    )
    items = []
    for row in pq.read_table(path).to_pylist():
        refs = tuple(" ".join(words(row[f"caption_{i}"])) for i in range(1, 6))
        if not all(refs):
            raise ValueError(f"Empty reference in {row['file_name']}")
        items.append(Example(row["file_name"], row["image"]["bytes"], refs))
    if len(items) != SIZES[split]:
        raise ValueError(f"Expected {SIZES[split]} rows in {split}, got {len(items)}")
    return items


def check_splits(**splits):
    """Stop on repeated identifiers or identical decoded RGB images."""
    names, pixels = set(), set()
    for split, rows in splits.items():
        for row in rows:
            key = sha256(row.image().tobytes()).digest()
            if row.name in names or key in pixels:
                raise ValueError(f"Duplicate image in {split}: {row.name}")
            names.add(row.name)
            pixels.add(key)


def vocabulary(train: list[Example], min_count: int = 2) -> list[str]:
    counts = Counter(w for row in train for ref in row.references for w in ref.split())
    return SPECIAL + sorted(w for w, count in counts.items() if count >= min_count)


def encode(rows, vocab, max_words):
    """Each training example is (image index, BOS + caption + EOS + padding)."""
    lookup = {word: i for i, word in enumerate(vocab)}
    indices, captions = [], []
    for i, row in enumerate(rows):
        for ref in row.references:
            ids = [lookup.get(word, UNK) for word in ref.split()[:max_words]]
            indices.append(i)
            captions.append([BOS] + ids + [EOS] + [PAD] * (max_words - len(ids)))
    return torch.tensor(indices), torch.tensor(captions)


def decode(sequence, vocab):
    tokens = []
    for token in sequence:
        if token == EOS:
            break
        if token >= len(SPECIAL):
            tokens.append(vocab[token])
    return " ".join(tokens)
