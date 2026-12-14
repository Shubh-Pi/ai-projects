# Text Emotion Detection with GoEmotions

## Abstract

A short comment can express more than one emotion. This project uses GoEmotions to predict up to 28 emotion labels, compares two classical text models, and demonstrates the final model in a Flask app. The displayed scores are predictions of dataset labels, not psychological measurements.

## 1. Problem and objectives

A comment can express more than one emotion. This project formulates emotion detection as multi-label classification, documents a public dataset and its preparation, explores label distributions, compares a baseline with a final model, evaluates on held-out data, and demonstrates inference through a web app.

## 2. Dataset and data preparation

**Source:** Google Research [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions), simplified configuration on Hugging Face (`google-research-datasets/go_emotions`). GoEmotions contains English Reddit comments with 27 emotion categories plus neutral. The simplified splits contain 43,410 training, 5,426 validation, and 5,427 test examples.

| Column | Meaning | Use |
|---|---|---|
| `text` | English Reddit comment | TF-IDF input text |
| `labels` | List of integer emotion IDs | Converted to 28-column multi-hot targets |
| `id` | Dataset comment identifier | Dataset record identification; not a model feature |

**Cleaning and preparation:** no rows are dropped. A shared `clean_text` function lowercases text, removes URLs, punctuation, and repeated whitespace. Stop words are retained; no stemming or lemmatization is applied. `TfidfVectorizer` then tokenizes word sequences and builds unigram/bigram features. Its vocabulary is fitted on training comments only; validation and test text use that same fitted vocabulary. Emotion IDs are mapped to a multi-hot vector so one comment can have multiple positive labels. The notebook reports empty-text counts and visualizes label frequency and labels per comment.

## 3. Features and models

TF-IDF uses word unigrams and bigrams (`min_df=2`, `max_features=80,000`, `sublinear_tf=True`). Both models share the same train/test split, feature matrix and 0.50 threshold:

- **Baseline:** One-vs-Rest Multinomial Naive Bayes.
- **Final model:** One-vs-Rest Logistic Regression with class-balanced weights.

Each binary classifier returns a score for its emotion. The app selects all labels at or above the selected threshold. The models do not explicitly learn relationships between labels.

## 4. Evaluation and comparison

The fixed threshold is 0.50. Micro-F1 aggregates decisions over labels, macro-F1 gives labels equal weight, weighted-F1 accounts for label support, subset accuracy requires an exact match of all labels, and Hamming loss measures individual wrong label decisions.

| Model | Micro-F1 | Macro-F1 | Weighted-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|---:|
| One-vs-Rest Multinomial Naive Bayes (baseline) | 0.045 | 0.017 | 0.042 | 0.024 | 0.041 |
| One-vs-Rest Logistic Regression (final) | 0.503 | 0.443 | 0.527 | 0.248 | 0.055 |

On this run, the final model improves micro/macro F1 and exact-set accuracy. The Naive Bayes baseline has a lower Hamming loss, which can happen when a model makes fewer positive-label predictions under a heavily imbalanced label distribution; therefore, Hamming loss should be read alongside F1. Gratitude has the highest final-model label F1 (0.884); relief has the lowest (0.136). Full metrics are in `artifacts/metrics.json`, per-label scores in `artifacts/classification_report.txt`, and TP/FP/FN/TN counts in `artifacts/per_label_confusion.csv`.

## 5. Notebook and system design

`emotion_detection_goemotions.ipynb` is organized into imports, data loading/schema, cleaning/preparation, EDA, TF-IDF features, model training, evaluation/comparison, example prediction, and limitations. Run it top to bottom to reproduce the analysis. `train_model.py` performs training and writes the final model and evaluation artifacts. The Flask app loads the saved vectorizer/classifier, scores each emotion for submitted text, applies the selected threshold, and displays the resulting labels and top scores.

## 6. Limitations and responsible use

- Reddit comments and annotation conventions may not represent other platforms, communities, or languages.
- Human emotion annotation is subjective; model labels are approximations of the dataset labels.
- Sarcasm, missing context, slang, code-switching, and cultural variation can cause errors.
- Independent one-vs-rest classifiers ignore relationships between labels.
- Scores are not calibrated probabilities or evidence of a person's inner state.
- Do not use the app for diagnosis, hiring, discipline, surveillance, or other high-impact decisions.

## 7. Project classification and conclusion

The attached WeIntern brief identifies this assignment as an **AI/ML minor project**. The implementation meets the brief's AI/ML outcomes: organized notebook, documented dataset and preparation, baseline comparison, model evaluation, demo interface, README, requirements files, report, and final presentation. The separate REST API, database, Docker, CI/CD, and deployment checklist in the brief is explicitly for Java/Python/MERN full-stack tracks, so it is not assumed to apply to this AI/ML assignment.

## References

1. Google Research, [GoEmotions dataset README](https://github.com/google-research/google-research/blob/master/goemotions/README.md).
2. Demszky et al. (2020), [GoEmotions: A Dataset of Fine-Grained Emotions](https://aclanthology.org/2020.acl-main.372/), ACL 2020.
3. Scikit-learn, [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html), and [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).

