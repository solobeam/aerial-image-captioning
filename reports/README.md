# Evaluation notes

[Project](../README.md) · [Raw scores](metrics.json) · [All 210 predictions](predictions.jsonl)

## Two ways to get a high score for the wrong reason

| ![Parking lot](../assets/UCM_1532.jpg) | ![Road intersection](../assets/UCM_1101.jpg) | ![Street with a zebra crossing](../assets/UCM_1179.jpg) |
|---|---|---|
| **1532** · Parking lot | **1101** · Busy junction | **1179** · Crosswalk and intersection |

**A repeated phrase.** The selected model produces `lots of cars parked neatly in the parking lot` for both 1532 and 1101. Rows of cars are a strong cue. In the second image the model misses the crossing roads. The generator repeats training text on 192 of 210 images.

**A reference error.** On 1179 the model says `an intersection with some houses and plants at the corners`. All five supplied references instead describe farmland or cropland. The main intersection is clearly visible. We kept the original references and the image in the benchmark. A low lexical score can flag a data problem as well as a model error.

## Protocol

- **Split.** Original [Parquet snapshot](https://huggingface.co/datasets/caglarmert/UCM-captions/tree/393e3704f8b004c6878407280e24e3e09632005b) with 1,680 training images, 210 validation images and 210 test images. Five captions stay with each image. File IDs and hashes of decoded RGB pixels are checked for duplicates. This does not rule out neighbouring or visually similar areas.
- **Preprocessing.** Resize RGB to 224 × 224 and normalize with ImageNet statistics. Lowercase English words and numbers, keep internal apostrophes, remove punctuation. Build the 308-token vocabulary on training captions only, with a minimum frequency of two and four special tokens. A 28-word cap leaves room for the longest observed reference (22 words).
- **Training.** PyTorch 2.8 on Apple MPS, seed 42, batch size 128. AdamW, weight decay 0.01, gradient norm clipped to 1, cosine schedule. Initial learning rates are 0.0015 for the decoder in stage one, then 0.00035 for the decoder and 0.00008 for the CNN tail. BatchNorm statistics remain fixed.
- **Selection.** Choose the lowest token-weighted validation negative log-likelihood per stage. The first stage peaks at epoch 10, the second at epoch 6. The frozen model has the lower validation loss across stages. The test set is excluded from fitting, vocabulary building and selection.
- **Decoding.** Start with `<bos>`. Take the highest-scoring valid token at each step until `<eos>` or 28 words. Mask padding, the start token and unknown words.
- **Nearest neighbour.** Average each frozen MobileNet feature map spatially, normalize the vector and find the training image with maximum cosine similarity. Always return its first normalized caption.
- **Shuffled control.** Reassign the selected model's captions to other test images by cyclically shifting a random ordering. No image retains its own prediction index. Average scores over 30 permutations with seed 42.

## Reading the numbers

**BLEU-4** is corpus-level SacreBLEU with exponential smoothing, five references per image and no extra tokenization. **ROUGE-L** is the mean of the best word-level longest-common-subsequence F1 against each image's five references. Both use a 0–100 scale. Neither measures factual accuracy.

For uncertainty, we resample 210 image IDs with replacement 5,000 times, preserving model pairs and all references for each image. The percentile intervals describe test-sample variability for these particular checkpoints. They exclude training-seed variability.

| ROUGE-L difference | Points | Paired 95% interval |
|---|---:|---:|
| Frozen CNN minus retrieval | −1.47 | [−4.31, +1.48] |
| Tuned CNN minus frozen CNN | +0.33 | [−1.20, +1.93] |

Both intervals include zero. The [evaluation code](../captioning/evaluate.py) writes the [metrics](metrics.json) and one JSON record per image. The [training log](training.json) contains the validation history and checkpoint choices.

A useful follow-up would be a separate, manually checked set of unfamiliar scenes with explicit object counts. This would test the difference between recognizing a tennis court and correctly counting three courts.
