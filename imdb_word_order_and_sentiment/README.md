# How Much Word Order Does IMDB Sentiment Classification Need?

A review can say "good acting" and still give the film a negative rating. So, does a classifier need to read the whole word sequence, or are short phrases enough? In this study, I compared three kinds of models that receive exactly the same input: the **first 600 cleaned words** of each review.

On the 25,000 official test reviews, the selected model reached **90.46% accuracy**. It is a small neural network that uses TF-IDF features of single words and adjacent word pairs.

[Open the notebook to see the experiments, learning curves and saved outputs.](./IMDB_Word_Order_and_Sentiment_PyTorch.ipynb)

## Data and method

- **Data.** The study uses the raw text of the [Stanford IMDB movie review dataset](https://ai.stanford.edu/~amaas/data/sentiment/). HTML tags are removed, the text is lower-cased, contractions such as *didn't* are kept, and each review is cut to 600 words. Only 4.91% of the training reviews are longer than this.
- **Validation split.** The 25,000 official training reviews are split into **20,004 for training** and **4,996 for validation**. Reviews with identical cleaned text always stay on the same side, so the same input cannot appear in both sets.
- **Training.** Each run keeps the checkpoint with the lowest validation loss (BCE). Training stops after three epochs without improvement, or after 15 epochs.
- **Fair comparisons.** Each planned comparison changes one field in the study plan, and the code checks this before training. Every setting runs with the same three seeds (23, 42 and 77), so the settings can be compared seed by seed.
- **Final model.** The setting with the highest mean validation accuracy wins. This rule was fixed in advance. The winner is retrained on all 25,000 training reviews and then evaluated on the test set **once**.

## Experiments

| Group | Model | Settings compared |
|---|---|---|
| A | Transformer encoder (one layer, width 64) | With or without position embeddings, 2 or 4 heads, batch size 32 or 64, RMSprop or Adam, a lower Adam learning rate, Adam with warm-up |
| B | Bidirectional LSTM | Learned word vectors, frozen random vectors, frozen GloVe vectors |
| C | Small neural network on word features | Binary single words, binary single words and word pairs, TF-IDF single words and word pairs |

In total, this gives 13 settings x 3 seeds = 39 training runs, plus one final model.

## Results

**Effect of one change, seed by seed** (validation accuracy, percentage points):

| Change | Seed 23 | Seed 42 | Seed 77 |
|---|---:|---:|---:|
| Add word pairs | +0.761 | +0.901 | +0.821 |
| Binary to TF-IDF | +0.841 | +0.280 | +0.420 |
| Add position embeddings (Transformer) | -1.461 | -0.801 | -2.202 |
| Frozen random to frozen GloVe vectors (BiLSTM) | +6.045 | +5.444 | +6.025 |
| Learned to frozen random vectors (BiLSTM) | -3.203 | -4.824 | -5.464 |
| Two to four attention heads | -1.241 | +0.060 | +0.280 |
| Adam with warm-up | -0.380 | +1.181 | +1.001 |

**Best setting in each group** (mean validation accuracy over three seeds):

| Group | Best setting | Mean validation accuracy |
|---|---|---:|
| C | TF-IDF single words and word pairs | **91.08%** |
| B | BiLSTM with frozen GloVe vectors | 88.10% |
| A | Transformer without position embeddings | 87.98% |

**Final test** (selected model, threshold 0.5):

| Measure | Value |
|---|---:|
| Accuracy | **90.46%** (22,615 of 25,000) |
| ROC AUC | 0.968 |
| Positive class: precision / recall / F1 | 92.27% / 88.32% / 0.9025 |
| Missed positive reviews | 1,460 |
| Negative reviews labelled positive | 925 |

## What the results show

- **Local phrases were useful.** Word pairs improved the word-feature model in every seed.
- **More order information did not always help.** Position embeddings lowered the Transformer's accuracy in every seed. This applies to the small Transformer tested here; it does not mean that word order is unimportant in general.
- **Pretraining mattered for the BiLSTM.** When both sets of vectors were frozen, GloVe gave a clear gain.
- **Some changes were unclear.** More attention heads and Adam with warm-up helped in some seeds but not in others.
- **The final model has a clear weakness.** When it predicts a positive review, it is usually right, but it misses more positive reviews than negative ones. It also gave *"Not bad at all. I expected much worse."* a positive score of only 0.007. One example cannot show how often this kind of error happens, but it shows the limit of word-pair features with negation.

## Limitations

- The groups differ in more than word order: their features, model size, training method and outside data (GloVe) also differ. So the gap between groups cannot be explained by word order alone.
- Three seeds on one validation split cannot prove that an effect holds in general.
- The lower Adam learning rate and one GloVe run reached the 15-epoch limit, so a longer budget might change those results.
- On the GPU, one attention step in the Transformer is not fully deterministic, so a new run may give slightly different numbers.
- 123 test reviews match a training review after cleaning and truncation. These reviews are included in the reported 90.46%.
- Only the selected model was evaluated on the test set, so the other settings have validation scores only.

## Files in this folder

| File | What it contains |
|---|---|
| `IMDB_Word_Order_and_Sentiment_PyTorch.ipynb` | The full study, with all saved outputs |
| `imdb_review_inference.py` | The cleaning, feature and model code used for prediction |
| `weights.pt` | The trained weights of the final model |
| `features.joblib` | The fitted TF-IDF vocabulary and weights |
| `model_spec.json` | The settings of the final model |
| `selection.json` | The choice that was locked before the test set was used |
| `software.json` | The software versions used for the final model |
| `bundle_manifest.json` | SHA-256 fingerprints of the files above |

The notebook created these model files in its final step and checked that a raw review gets the same score before saving and after loading.

## Try the trained model

See [Try the trained model](../README.md#try-the-trained-model) in the main README. It shows how to score your own review on a CPU, without downloading IMDB or GloVe and without training.

`features.joblib` uses Python's pickle format, so only load it from a source you trust. To check that the files have not changed, run this from the repository root:

```python
import hashlib, json
from pathlib import Path

folder = Path("imdb_word_order_and_sentiment")
manifest = json.loads((folder / "bundle_manifest.json").read_text())
for name, expected in manifest.items():
    actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    print(f"{name:28s}", "OK" if actual == expected else "CHANGED")
```

## Reproduce the study

1. Open the notebook in Google Colab, or in VS Code with a Colab kernel, and choose a GPU runtime.
2. Choose **Run all** and allow the Google Drive mount. No settings need to be changed.

The notebook downloads the IMDB archive and GloVe 6B (about 0.8 GB). In the saved run, the 39 training runs took about 80 minutes on a T4 GPU, plus time for downloads and data preparation. Results are saved to `MyDrive/IMDB_Word_Order_Study/`. If the runtime disconnects, run all cells again: finished runs that pass the file check are reused.

**Tools:** PyTorch, Lightning, scikit-learn, pandas and Matplotlib.
