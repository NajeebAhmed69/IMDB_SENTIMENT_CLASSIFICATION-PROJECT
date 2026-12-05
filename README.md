# 🎬 IMDB Movie Review Sentiment Analysis

A natural-language-processing project that classifies movie reviews as **positive** or **negative**. It compares a classical **TF-IDF + Logistic Regression** baseline with two neural text classifiers built in TensorFlow/Keras: an **embedding with average pooling** model and a **Bidirectional LSTM**.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Najeeb%20Ahmed-blue?logo=linkedin)](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
[![GitHub](https://img.shields.io/badge/GitHub-NajeebAhmed69-black?logo=github)](https://github.com/NajeebAhmed69)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Dataset](#dataset)
4. [Tools and Technologies](#tools-and-technologies)
5. [Project Workflow](#project-workflow)
6. [Text Preprocessing](#text-preprocessing)
7. [Models](#models)
8. [Training Strategy](#training-strategy)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Results](#results)
11. [Error Analysis](#error-analysis)
12. [How to Run](#how-to-run)
13. [Predicting New Reviews](#predicting-new-reviews)
14. [Troubleshooting](#troubleshooting)
15. [Experiments](#experiments)
16. [Limitations](#limitations)
17. [Future Improvements](#future-improvements)
18. [Author](#author)
19. [Acknowledgements and License](#acknowledgements-and-license)

---

## Project Overview

```text
Raw review text
      ↓
Clean text and split into train / validation / test
      ↓
Baseline: TF-IDF → Logistic Regression
      ↓
Model A: TextVectorization → Embedding → Average pooling → Dense → Sigmoid
      ↓
Model B: TextVectorization → Embedding → Bidirectional LSTM → Dense → Sigmoid
      ↓
Compare accuracy, precision, recall, F1, PR-AUC
      ↓
Error analysis and predictions on new reviews
```

The project covers text vectorization, word embeddings, sequence models, threshold selection, model comparison, and error analysis.

---

## Problem Statement

Given the text of a movie review, predict whether the reviewer's overall sentiment is positive or negative.

- **Task type:** Binary text classification
- **Input:** Raw review text
- **Output:** Probability of positive sentiment
- **Decision rule:** Probability at or above the selected threshold means Positive; otherwise Negative

---

## Dataset

- **Name:** Large Movie Review Dataset (IMDB, `aclImdb`)
- **Training reviews:** 25,000
- **Test reviews:** 25,000
- **Classes:** Negative (0) and Positive (1)
- **Class balance:** Balanced
- **Source:** Stanford AI Lab, downloaded directly in the notebook

```text
[https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz](https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz)
```

The reviews are highly polar movie reviews. Labels are derived from the ratings attached to the reviews rather than from a separate manual reading of each text, so some labels may disagree with the written opinion.

### Data split

| Split | Source | Reviews | Purpose |
|---|---|---:|---|
| Training | 80% of training reviews | 20,000 | Fit models |
| Validation | 20% of training reviews, stratified | 5,000 | Early stopping, model and threshold selection |
| Test | Original test set | 25,000 | Final evaluation, used once |

---

## Tools and Technologies

| Category | Tools |
|---|---|
| Language | Python 3 |
| Deep learning | TensorFlow, Keras |
| Classical ML | scikit-learn |
| Data handling | NumPy, Pandas |
| Visualization | Matplotlib |
| Environment | Jupyter Notebook / Google Colab |

---

## Project Workflow

1. Download and extract the IMDB dataset.
2. Read positive and negative reviews from their folders.
3. Remove HTML line-break tags from review text.
4. Create a stratified train/validation split.
5. Explore review lengths and class balance.
6. Train a TF-IDF + Logistic Regression baseline.
7. Build a `TextVectorization` layer fitted on training text only.
8. Train an embedding + average pooling model.
9. Train a Bidirectional LSTM model.
10. Select decision thresholds using validation data.
11. Evaluate all models once on the test set.
12. Analyze errors and learned words.
13. Save the best neural model and predict new reviews.

---

## Text Preprocessing

| Step | Description |
|---|---|
| HTML cleanup | `<br />` tags replaced with spaces |
| Standardization | Lowercasing and punctuation stripping inside `TextVectorization` |
| Tokenization | Whitespace-based word tokens |
| Vocabulary | Top 20,000 tokens, fitted on training text only |
| Sequence length | Reviews padded or truncated to 250 tokens |
| Padding mask | `mask_zero=True` so padding is ignored by the embedding layers |

Fitting the vocabulary and TF-IDF vectorizer on training data only prevents leakage from validation and test data.

---

## Models

### Baseline: TF-IDF + Logistic Regression

| Setting | Value |
|---|---|
| Features | Up to 50,000 TF-IDF features |
| N-grams | Unigrams and bigrams |
| Stop words | English stop words removed |
| Classifier | Logistic Regression (`C=4.0`) |

This baseline shows whether the neural networks add real value.

### Model A: Embedding + Average Pooling

| Layer | Details |
|---|---|
| Input | Raw string |
| TextVectorization | 20,000 tokens, sequence length 250 |
| Embedding | 64 dimensions, masking enabled |
| GlobalAveragePooling1D | Averages word vectors |
| Dropout | 0.4 |
| Dense | 32 units, ReLU |
| Dropout | 0.3 |
| Output | Dense(1), sigmoid |

Fast and simple, but it ignores word order.

### Model B: Bidirectional LSTM

| Layer | Details |
|---|---|
| Input | Raw string |
| TextVectorization | 20,000 tokens, sequence length 250 |
| Embedding | 64 dimensions, masking enabled |
| Bidirectional LSTM | 64 units, dropout 0.2 |
| Dropout | 0.4 |
| Dense | 32 units, ReLU |
| Output | Dense(1), sigmoid |

Reads each review forward and backward, so it can use word order and context. Training is slower, so a GPU helps.

### Loss and optimizer

- **Loss:** Binary cross-entropy
- **Optimizer:** Adam, learning rate 1e-3
- **Metrics:** Accuracy and PR-AUC

---

## Training Strategy

- Batch size 64
- Early stopping on validation loss with best-weight restoration
- Dropout and masking to reduce overfitting
- Thresholds chosen on the validation set by maximizing F1, never on the test set
- Test set used only once for final reporting

---

## Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Share of correct predictions |
| Precision | Of predicted positives, how many are truly positive |
| Recall | Of true positives, how many are found |
| F1-score | Balance between precision and recall |
| PR-AUC | Quality across all thresholds |
| Confusion matrix | Counts of true and false positives and negatives |
| Learning curves | Training versus validation loss and accuracy |

---

## Results

> Replace the placeholders with your own measured values. Do not report numbers you did not measure.


### Best model result

- **Best model:** `<model name>`
- **Misclassified test reviews:** 2,960 out of 25,000
- **Test accuracy:** approximately 88.2%

### Visual results

Add your own images here:

- Review-length distribution
- Learning curves for both neural models
- Confusion matrices for all three models
- Most positive and most negative words from the baseline

---

## Error Analysis

Reviewing the most confident mistakes showed several patterns:

| Pattern | Description |
|---|---|
| Possible label noise | Some reviews read as clearly positive or negative but carry the opposite label |
| Negation | Phrases such as "wasn't that bad" are hard for models that rely on individual words |
| Mixed sentiment | Reviews that start negative and become positive, or the reverse |
| Sarcasm | Positive words used in a negative sense |
| Plot descriptions | Negative words describing a story rather than the reviewer's opinion |

> Add your own count here, for example: "In an audit of the 20 most confident mistakes, `<N>` appeared to be mislabeled."

Because of label noise and ambiguous reviews, no model is expected to reach 100% accuracy on this dataset.

---

## How to Run

### Requirements

```text
tensorflow
scikit-learn
pandas
numpy
matplotlib
```

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

### Steps

Run the notebook cells in this order:

| Order | Step |
|---|---|
| 1 | Install libraries |
| 2 | Imports and settings |
| 3 | Download the dataset |
| 4 | Load and clean reviews |
| 5 | Train/validation split |
| 6 | Explore text |
| 7 | TF-IDF baseline |
| 8 | Text vectorization and data pipelines |
| 9 | Model A: embedding + average pooling |
| 10 | Model B: Bidirectional LSTM |
| 11 | Learning curves |
| 12 | Choose thresholds on validation data |
| 13 | Validation comparison |
| 14 | Final test evaluation |
| 15 | Confusion matrices and report |
| 16 | Error analysis |
| 17 | Save model and predict new reviews |

> Use the test set only once, after all tuning is finished.

### Hardware note

The Bidirectional LSTM is slow on CPU. Use a GPU runtime in Google Colab, or reduce the sequence length and batch cost.

---

## Predicting New Reviews

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras

model = keras.models.load_model("imdb_sentiment_model.keras")

reviews = [
    "An absolutely brilliant film with superb acting and a moving story.",
    "A boring, predictable mess. I wanted my two hours back."
]

ds = tf.data.Dataset.from_tensor_slices(np.array(reviews)).batch(8)
probs = model.predict(ds, verbose=0).ravel()

for text, p in zip(reviews, probs):
    label = "Positive" if p >= 0.5 else "Negative"
    print(f"{label} ({p:.1%}): {text}")
```

The saved model includes the `TextVectorization` layer, so it accepts raw text directly.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `tensorflow_datasets` has no attribute `load` | Use the direct Stanford download in this project instead of `tensorflow_datasets` |
| `UnicodeEncodeError` when saving the model on Windows | The vocabulary contains characters that the default Windows encoding cannot write. Clean the vocabulary or strip non-ASCII characters from the text before building it |
| BiLSTM training is too slow | Use a GPU, reduce sequence length, or increase batch size |
| Out-of-memory error | Reduce batch size |
| Dataset folder not found | List the working directory and set the dataset path manually |

---

## Experiments

| Experiment | Change | What to observe |
|---|---|---|
| 1 | Sequence length 128, 250, or 500 | Effect of truncation |
| 2 | Vocabulary size 5k, 20k, or 50k | Effect of vocabulary size |
| 3 | Embedding dimension 32, 64, or 128 | Capacity versus overfitting |
| 4 | LSTM versus GRU | Speed and accuracy |
| 5 | Train on 10% of the data | Neural networks versus TF-IDF with little data |
| 6 | Ensemble TF-IDF and BiLSTM probabilities | Whether combining models helps |
| 7 | Pretrained embeddings such as GloVe | Gain from pretraining |
| 8 | Fine-tune a small transformer | Accuracy gain versus compute cost |

---

## Limitations

- Labels are derived from ratings and may disagree with the review text.
- Reviews are truncated to a fixed length, so information in long reviews can be lost.
- The models handle negation, sarcasm, and mixed sentiment imperfectly.
- Performance may drop on text from other domains, such as tweets or product reviews.
- Probabilities are not guaranteed to be perfectly calibrated.
- Results depend on random initialization, so repeated runs may differ slightly.

---

## Future Improvements

- Use pretrained word embeddings or a pretrained transformer
- Ensemble the baseline with neural models
- Add attention or a hierarchical model for long reviews
- Calibrate predicted probabilities
- Add explainability for individual predictions
- Test on other review domains
- Add cross-validation and multiple random seeds for more reliable comparisons

---

## Author

**Najeeb Ahmed**
Machine Learning and Data Science Learner

- 💼 LinkedIn: [Najeeb Ahmed](https://www.linkedin.com/in/najeeb-ahmed-346110262/)
- 💻 GitHub: [NajeebAhmed69](https://github.com/NajeebAhmed69)
- 📧 Email: [najeebahmd69@gmail.com](mailto:najeebahmd69@gmail.com)

If you found this project useful or have suggestions, feel free to connect or open an issue.

---

## Acknowledgements and License

- Dataset: Large Movie Review Dataset by Maas et al., hosted by the Stanford AI Lab.
- Frameworks: TensorFlow, Keras, scikit-learn, Matplotlib, Pandas, NumPy.

Check the dataset's terms and citation requirements on its source page, and add your own project license here, for example MIT.
