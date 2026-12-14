# Text Emotion Detection

A small NLP project that predicts **one or more of 27 emotion categories plus neutral** in a short English comment. It uses the GoEmotions simplified dataset, TF-IDF features, and independent per-label classifiers. A Flask app demonstrates predictions.

## Run the app

From this folder in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`. A trained model is included in `artifacts/`. To retrain and regenerate results, run `python train_model.py`; GoEmotions is downloaded from Hugging Face on first use.

## Methods and results

The model compares a One-vs-Rest Multinomial Naive Bayes baseline with class-weighted One-vs-Rest Logistic Regression. Both use the same 43,410-example training split, held-out 5,427-example test split, TF-IDF features, and 0.50 per-label threshold.

| Model | Micro-F1 | Macro-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes baseline | 0.045 | 0.017 | 0.024 | 0.041 |
| Logistic Regression final model | 0.503 | 0.443 | 0.248 | 0.055 |

The final model's weighted-F1 is 0.527. Full results are in `artifacts/metrics.json`, per-label results in `artifacts/classification_report.txt`, and label-wise TP/FP/FN/TN counts in `artifacts/per_label_confusion.csv`.

## Study guide

`STUDY_GUIDE.md` explains the code file by file, the model and metric choices, likely viva questions, the live demo, and a practice order.

## Notebook

The organized notebook covers data loading and schema, preparation/cleaning, EDA, feature extraction, model training, baseline comparison and evaluation:

```powershell
python -m pip install -r notebook-requirements.txt
jupyter notebook emotion_detection_goemotions.ipynb
```

## Team of five presenters

| Presenter | Topic |
|---|---|
| 1 | Problem, multi-label objective, project scope and pipeline |
| 2 | GoEmotions, data splits, multi-hot labels, cleaning and EDA |
| 3 | TF-IDF, Naive Bayes baseline, Logistic Regression final model and Flask demo |
| 4 | Multi-label metrics, comparison results and per-label error analysis |
| 5 | Live demo, limitations and conclusion |

Each person has two slides in the final presentation and should have similar speaking time. See `PRESENTATION.md` for the slide assignment.

## Project category

The attached WeIntern details document places Emotion Detection from Text under its **AI/ML Minor Project** track. This implementation is aligned with that brief's AI/ML checklist. Its full-stack Java/Python/MERN checklist is separate and is not applied to this AI/ML project.

## Limitations and responsible use

GoEmotions contains Reddit comments with human-annotated emotion labels; annotations are subjective. The model may miss context, sarcasm, slang, cultural differences, and multilingual text. Its scores are not calibrated certainty about a person's feelings. Do not use outputs for high-impact decisions.

## References

- Google Research, [GoEmotions dataset README](https://github.com/google-research/google-research/blob/master/goemotions/README.md)
- Demszky et al. (2020), [GoEmotions: A Dataset of Fine-Grained Emotions](https://aclanthology.org/2020.acl-main.372/)
- Scikit-learn docs: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), and [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
