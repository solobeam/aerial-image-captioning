"""Inspect spatial cross-attention during greedy decoding of one image."""

import math

from PIL import Image
import torch

from .data import PREPROCESS
from .model import Captioner


@torch.inference_mode()
def trace_attention(
    model: Captioner, vocab: list[str], image: Image.Image, *, layer: int = -1
) -> tuple[list[str], torch.Tensor]:
    """Return generated words and CPU weights [word, head, row, column].

    The decoder normally suppresses attention weights. Record the last query
    of each prefix, then replay only the selected cross-attention module.
    Generation itself uses the standard, unmodified model.generate path.
    """
    attention = model.decoder.layers[layer].multihead_attn
    queries = []
    memory = None

    def capture(_module, inputs, _output):
        nonlocal memory
        query, memory, _ = inputs  # visual keys and values share the same tensor
        queries.append(query[:, -1:].clone())

    was_training = model.training
    model.eval()
    try:
        batch = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(model.spatial.device)
        features = model.trunk(batch)
        handle = attention.register_forward_hook(capture)
        try:
            caption = model.generate(features, vocab)[0]
        finally:
            handle.remove()

        # Cross-attention has no causal mask over the 49 visual keys. Queries
        # from different time steps can therefore be evaluated in one call.
        _, weights = attention(
            torch.cat(queries, dim=1),
            memory,
            memory,
            need_weights=True,
            average_attn_weights=False,
        )
    finally:
        model.train(was_training)

    words = caption.split()
    # Query zero (BOS) predicts word one. Drop only the terminal EOS step,
    # if present. A caption stopped by max_words keeps its final word.
    maps = weights[0, :, :len(words)].transpose(0, 1)
    return words, maps.unflatten(-1, (7, 7)).cpu()


def plot_attention(
    image: Image.Image, words: list[str], maps: torch.Tensor, *,
    head: int | None = None, step: int | None = None,
):
    """Plot every word or one 1-based step. Head indices start at zero.

    The scale is shared across the entire caption, even in single-step mode.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import PercentFormatter

    if not words:
        raise ValueError("The decoder emitted EOS before generating any words.")
    if len(words) != len(maps):
        raise ValueError("Expected one attention map per word.")
    if step is not None and not 1 <= step <= len(words):
        raise ValueError(f"Choose a step between 1 and {len(words)}.")

    fields = maps.mean(dim=1) if head is None else maps[:, head]
    fields = fields.detach().cpu().numpy()
    norm = Normalize(0, math.ceil(float(fields.max()) * 100) / 100)
    colors = LinearSegmentedColormap.from_list(
        "focus", ["#0b1936", "#332867", "#a82f65", "#fc6242", "#ffb436", "#fff5a6"]
    )
    steps = [step] if step is not None else list(range(1, len(words) + 1))
    cols = min(4, len(steps) + 1)
    rows = math.ceil((len(steps) + 1) / cols)
    size = 3.46 if cols == 2 else 2.54
    height = (size + .13) * rows + .72
    fig = plt.figure(figsize=(size * cols, height), facecolor="white")
    grid = fig.add_gridspec(
        rows, cols, left=.022, right=.978, top=1-.39/height, bottom=.69/height,
        wspace=.075, hspace=.21,
    )
    for pos, i in enumerate([0, *steps]):
        ax = fig.add_subplot(grid[pos])
        ax.set_axis_off()
        ax.imshow(image, extent=(0, 7, 7, 0), origin="upper")
        label = f"{i:02}   {words[i - 1]}" if i else "Input"
        ax.set_title(label, loc="left", fontsize=11,
                     color="#182637", fontweight="bold", pad=7)
        if not i:
            continue
        field = fields[i - 1]
        ax.imshow(
            field, extent=(0, 7, 7, 0), origin="upper",
            interpolation="bilinear", interpolation_stage="data",
            cmap=colors, norm=norm, alpha=.62,
        )
        row, col = divmod(int(field.argmax()), 7)
        for color, width in [("#16202e", 2.1), ("white", 1.2)]:
            ax.add_patch(Rectangle((col, row), 1, 1, fill=False, edgecolor=color,
                                   linewidth=width, clip_on=False))
        ax.set_title(f"{field.max():.1%}", loc="right", fontsize=9, pad=7,
                     fontweight="normal", color="#455970")

    fig.text(.024, .36/height, "Cross-attention", ha="left", va="center",
             fontsize=10, color="#26394c", fontweight="bold")
    scale = fig.add_axes([.25, .34/height, .71, .105/height])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colors), cax=scale,
                       orientation="horizontal", format=PercentFormatter(1, decimals=1))
    bar.set_ticks([norm.vmax * i / 4 for i in range(5)])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, length=0, pad=3, colors="#455970")
    return fig
