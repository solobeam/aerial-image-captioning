# Aerial Image Captioning

English · [Русский](README.ru.md) &nbsp; / &nbsp; [Notebook](main.ipynb) · [Model](captioning/model.py) · [Test predictions](reports/predictions.jsonl)

A **1.62M-parameter PyTorch model** writes short English captions for aerial photographs. Can a Transformer describe a scene better than copying a caption from the most similar training image?

| Test image | ![Plane on a runway](assets/UCM_101.jpg) | ![River through trees](assets/UCM_1618.jpg) | ![Three tennis courts](assets/UCM_2042.jpg) |
|---|---|---|---|
| **Frozen CNN** | an airplane is surrounded with some cars in the airport | a river goes through a dense forest | there are two tennis courts arranged neatly and surrounded by some buildings |
| **Fine-tuned CNN** | there is an airplane on the runway | a river with dense forest on both banks of the river | there are two tennis courts arranged neatly and surrounded by some plants |

Actual greedy predictions on three selected test images. Fine-tuning removes the unsupported cars in the first caption. Both models count two courts where there are three.

## Try it locally

Both checkpoints and six examples are included. From the project root, using Python 3.13 on macOS or Linux, run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m captioning.predict assets/UCM_101.jpg
python -m captioning.predict --weights weights/tuned.pt assets/UCM_101.jpg
```

Replace the path with your own overhead photo or pass several paths. Inference works offline after installation. Device selection is automatic with a `--device cpu` override.

## Cross-attention by word

The default model generates **a river goes through a dense forest**. The highest weight falls on the channel for `river` and shifts to the trees at the lower left for `forest`. Even the two occurrences of `a` have different maps.

![Original aerial photo and seven word maps. The peak moves from the river near the centre to trees on the lower left.](assets/cross-attention.png)

Each panel averages the four heads of the last decoder layer at the step that predicted that word. Warmer colours indicate greater attention on a shared scale. The square marks the highest-weight cell in the 7 × 7 grid. Its percentage is the cell’s share of attention. Smoothing is for display only. A peak alone cannot establish what caused a prediction.

[Notebook, section 3](main.ipynb) also shows where the model focused when it incorrectly mentioned cars next to the plane. Use the [attention functions](captioning/attention.py) in the final cell to inspect another photo, layer, head or word.

## Results

The retrieval baseline scored highest on 210 held-out images. The generator produced a wider range of captions. Each prediction is compared with five human references.

| Method | BLEU-4 ↑ | ROUGE-L ↑ | Distinct captions |
|---|---:|---:|---:|
| Nearest training image | **78.84** | **84.82** | 109 |
| Transformer · frozen CNN | 76.24 | 83.35 | 131 |
| Transformer · fine-tuned CNN | 77.29 | 83.68 | **137** |
| Frozen model · shuffled image pairing | 7.77 | 24.42 | 131 |

**Does the image matter?** Shuffling the image–reference pairing drops BLEU-4 from 76.24 to 7.77. Yet 939 of 1,050 normalized test references also appear in training. Repeated wording helps explain why retrieval is competitive.

**Which checkpoint ships by default?** We selected the frozen CNN before test evaluation. Its validation loss was 0.4423 versus 0.4479 after fine-tuning. The paired 95% bootstrap interval for the ROUGE-L change after fine-tuning spans −1.20 to +1.93 points.

[Evaluation protocol and error analysis](reports/README.md) · [Metrics](reports/metrics.json) · [Training history](reports/training.json)

## Architecture

```text
224 × 224 RGB → MobileNetV3 Small → 7 × 7 feature grid → 49 visual tokens
                                                              ↓
   <bos> + previous words → Transformer decoder ← cross-attention
                                     ↓
                            next word or <eos>
```

The [decoder](captioning/model.py) has two layers, four attention heads and a hidden width of 128. It uses learned spatial and word positions. Training uses teacher forcing, a causal mask and token-level cross-entropy that ignores padding.

The [training loop](captioning/train.py) caches the frozen CNN trunk. Stage one trains the projection and decoder for 14 epochs. Stage two starts from the best validation checkpoint and unfreezes the final two CNN blocks for eight epochs, with a lower learning rate for the CNN.

## Reproduce the experiment

```bash
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m notebook main.ipynb
```

The notebook runs offline with the bundled weights and reports. For the full benchmark, run the commands below from the same environment.

```bash
# Check the bundled weights on all 210 test images
python -m captioning.evaluate --bundled

# Train both stages, then evaluate the new checkpoints
python -m captioning.train
python -m captioning.evaluate
```

The first benchmark downloads [UCM-Captions](https://huggingface.co/datasets/caglarmert/UCM-captions/tree/393e3704f8b004c6878407280e24e3e09632005b). Training also downloads [ImageNet weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html). Bundled evaluation writes to `runs/check/` and fresh training to `runs/ucm/`. Seed 42 is fixed. Results may vary across hardware.

## Scope and credits

The model is specialized for overhead scenes. It can hallucinate objects, repeat phrases and miscount. Its scores do not establish reliability on new geographic regions or everyday photos.

[UC Merced Land Use imagery](https://www.tensorflow.org/datasets/catalog/uc_merced) comes from the USGS National Map. Captions follow [Qu et al., *Deep semantic understanding of high resolution remote sensing image*](https://opus.lib.uts.edu.au/handle/10453/102567). The training corpus is fetched separately.
