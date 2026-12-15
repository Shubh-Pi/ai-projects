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

## Deploy on Render

The repository includes a Render Blueprint at [`../render.yaml`](../render.yaml). Connect the GitHub repository to Render and create a Blueprint from that file; it sets the project subdirectory, a lightweight runtime dependency list, and the Gunicorn start command. The deployment pins Python 3.15.1 and scikit-learn 1.9.1 to match the environment used to create the saved model artifact. If creating a Web Service manually, use root directory `Text_Emotion_Detection`, build command `pip install -r requirements-deploy.txt`, and start command `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 2`.

## Methods and results

The live app uses class-weighted One-vs-Rest Logistic Regression with TF-IDF features. We compare it with a One-vs-Rest Multinomial Naive Bayes baseline and a DistilBERT transformer. All use the same GoEmotions simplified splits (43,410 train, 5,426 validation, 5,427 test examples). The direct comparison below uses a fixed 0.50 threshold.

| Model | Micro-F1 | Macro-F1 | Weighted-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes baseline | 0.045 | 0.017 | 0.042 | 0.024 | 0.041 |
| TF-IDF + Logistic Regression | 0.503 | 0.443 | 0.527 | 0.248 | 0.055 |
| DistilBERT | 0.558 | 0.375 | 0.516 | 0.433 | 0.030 |

A further score-fusion experiment selected blend weights and thresholds using validation micro-F1, then evaluated the selected configurations on the held-out test split:

| Validation-selected model | DistilBERT weight | Threshold | Micro-F1 | Macro-F1 | Weighted-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.00 | 0.60 | 0.511 | 0.449 | 0.520 | 0.307 | 0.044 |
| DistilBERT | 1.00 | 0.25 | 0.600 | 0.440 | 0.583 | 0.417 | 0.036 |
| Hybrid score blend | 0.75 | 0.35 | 0.603 | 0.446 | 0.584 | 0.441 | 0.034 |

The hybrid leads on micro-F1, weighted-F1, subset accuracy, and Hamming loss among these validation-tuned settings; TF-IDF is slightly higher on macro-F1. The hybrid’s improvement over DistilBERT is modest, so this is a promising experimental candidate rather than proof that it will generalize better. The blend uses 75% DistilBERT scores and 25% TF-IDF Logistic Regression scores. The live app remains on TF-IDF Logistic Regression while deployment feasibility is reviewed. Full results are in `artifacts/metrics.json`; the experiment code is in `transformer_comparison_goemotions_kaggle.ipynb`.

DistilBERT was fine-tuned for three epochs on a Kaggle Tesla T4. Its standalone fixed-threshold results use 0.50; the tuned comparison uses thresholds selected on validation data. These scores are not calibrated certainty about a person's feelings.

## Notebook

The organized classical-model notebook covers data loading and schema, preparation/cleaning, EDA, feature extraction, training, and evaluation. The executed Kaggle notebook records the DistilBERT comparison and its outputs:

```powershell
python -m pip install -r notebook-requirements.txt
jupyter notebook emotion_detection_goemotions.ipynb
```

Open `transformer_comparison_goemotions_kaggle.ipynb` in Kaggle with a GPU accelerator to review or rerun the transformer experiment.

## Project category

The attached WeIntern details document places Emotion Detection from Text under its **AI/ML Minor Project** track. This implementation is aligned with that brief's AI/ML checklist. Its full-stack Java/Python/MERN checklist is separate and is not applied to this AI/ML project.

## Limitations and responsible use

GoEmotions contains Reddit comments with human-annotated emotion labels; annotations are subjective. The model may miss context, sarcasm, slang, cultural differences, and multilingual text. Its scores are not calibrated certainty about a person's feelings. Do not use outputs for high-impact decisions.

## References

- Google Research, [GoEmotions dataset README](https://github.com/google-research/google-research/blob/master/goemotions/README.md)
- Demszky et al. (2020), [GoEmotions: A Dataset of Fine-Grained Emotions](https://aclanthology.org/2020.acl-main.372/)
- Scikit-learn docs: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), and [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
