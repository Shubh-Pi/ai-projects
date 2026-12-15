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

The deployed app uses class-weighted One-vs-Rest Logistic Regression with TF-IDF features. The project compares it with a One-vs-Rest Multinomial Naive Bayes baseline and a DistilBERT transformer. All three use the same GoEmotions simplified train/test splits (43,410 train and 5,427 test examples) and a 0.50 per-label threshold for the reported test metrics.

| Model | Micro-F1 | Macro-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes baseline | 0.045 | 0.017 | 0.024 | 0.041 |
| TF-IDF + Logistic Regression (deployed app) | 0.503 | 0.443 | 0.248 | 0.055 |
| DistilBERT (`distilbert-base-uncased`) | 0.558 | 0.375 | 0.433 | 0.030 |

The TF-IDF Logistic Regression model's weighted-F1 is 0.527; DistilBERT's is 0.516. DistilBERT scores higher on micro-F1, subset accuracy, and Hamming loss, while Logistic Regression scores higher on macro-F1 and weighted-F1. The app continues to use Logistic Regression because the comparison is mixed and the current app is built around its lightweight scikit-learn artifact. DistilBERT was fine-tuned for three epochs on a Kaggle Tesla T4. Its best threshold of 0.25 was selected on validation data; the direct comparison above uses 0.50, and the tuned threshold has not been evaluated on the test set. Full classical-model results are in `artifacts/metrics.json`; the executed experiment is in `transformer_comparison_goemotions_kaggle.ipynb`.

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
