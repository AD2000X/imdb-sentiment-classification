# IMDB Sentiment Classification

Can a model tell whether a movie review is positive or negative just by knowing which words appear? If it can also recognise phrases such as *not good*, how much does that help?

This repository explores these questions in two PyTorch studies using the [Stanford IMDB movie review dataset](https://ai.stanford.edu/~amaas/data/sentiment/). Both notebooks include their saved results. You can also try the trained model from Study 2 on your own review without running either notebook.

## The two studies

| Study | Main question | Main result |
|---|---|---|
| [1. Tuning a simple sentiment classifier](./imdb_movie_review_sentiment_classification_pytorch/imdb_movie_review_sentiment_classification_pytorch.ipynb) | How much can tuning improve a model that ignores word order? | Test accuracy rose from **88.55% to 89.08%**. The tuned model recognised more positive reviews, but also made more false positive predictions. |
| [2. How much does word order matter?](./imdb_word_order_and_sentiment/IMDB_Word_Order_and_Sentiment_PyTorch.ipynb) | Are short phrases enough, or do models that read the full sequence perform better? | Adding adjacent word pairs improved validation accuracy in all three seeds. The selected TF-IDF model reached **90.46%** on the official test set. |

### Study 1: What did tuning change?

The starting model used a four-unit hidden layer. Its input recorded whether each word appeared in a review, but not how often it appeared or where it occurred. I compared network size, learning rate and regularisation, then checked the two finalists across three random seeds.

The clearest difference was in the mistakes. On 25,000 test reviews, the tuned model **missed 223 fewer positive reviews**, but labelled **89 more negative reviews as positive**. Overall, it classified 134 more reviews correctly. The improvement came mainly from finding more positive reviews, not from improving every metric.

### Study 2: When did word order help?

I compared three approaches: a small network using word features, a bidirectional LSTM and a Transformer encoder. All models received the same first 600 cleaned words of each review. The study tested 13 settings across three random seeds and used validation results to select the final model.

- Adding adjacent word pairs to binary single-word features improved validation accuracy by **0.76 to 0.90 percentage points** across the three seeds.
- Adding learned position embeddings to the Transformer lowered validation accuracy in all three seeds. This finding applies to the Transformer tested here; it does not mean that word order is unimportant.
- The selected model used **TF-IDF features for single words and adjacent word pairs**, followed by a small neural network. It classified **22,615 of 25,000** test reviews correctly.

Even the selected model missed a phrase that most readers would understand. It gave *“Not bad at all. I expected much worse.”* a positive score of only **0.007**. Word pairs helped on average, but they did not guarantee that the model understood negation in an individual review.

## Try the trained model

Download the `imdb_word_order_and_sentiment/` folder and keep its files together. From the repository root, run the Python example below. You need PyTorch, NumPy, scikit-learn and joblib; the [saved software versions](./imdb_word_order_and_sentiment/software.json) are included for reference. A CPU is enough. You do not need to download IMDB or GloVe, or train a model.

```python
from pathlib import Path
import sys

bundle = Path("imdb_word_order_and_sentiment").resolve()
sys.path.insert(0, str(bundle))

from imdb_review_inference import load_bundle, predict_raw

model, features = load_bundle(bundle, device="cpu")

review = "The story started slowly, but the ending was worth the wait."
score = predict_raw(model, features, [review])[0]

print("Prediction:", "positive" if score > 0.5 else "negative")
print(f"Positive score: {score:.3f}")
```

Replace `review` with an English movie review of your own. To reproduce the training experiments instead, open the relevant notebook in Google Colab and follow its setup instructions.

## How to read the results

The studies use different text representations, validation splits and model-selection procedures. **89.08% and 90.46% are not a controlled comparison of word order.** For evidence about word pairs, compare the single-word and word-pair models *within Study 2*, where they used the same split and matched seeds.

Both studies use a familiar public benchmark. In Study 2, **123 official test reviews** matched a development review after cleaning and truncation. The reported 90.46% includes those reviews; it is the score on the full official test set, not on a separate collection of new reviews.
