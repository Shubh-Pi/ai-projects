# Text Emotion Detection

A multilabel text emotion project using the GoEmotions simplified dataset. The deployed Flask app predicts **one or more of 27 emotion categories plus neutral** with TF-IDF and independent Logistic Regression classifiers. DistilBERT and a hybrid were also evaluated as experiments; neither is deployed.

## Live demo

The current Render deployment uses the saved TF-IDF + Logistic Regression model: [open the app](https://text-emotion-detection-wrb9.onrender.com/). DistilBERT and the hybrid results below are experimental and are not deployed.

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

The blend uses 75% DistilBERT scores and 25% TF-IDF Logistic Regression scores. Its weight and global threshold were selected on validation micro-F1; results below are from the held-out test split. The hybrid leads this comparison on micro-F1, weighted-F1, subset accuracy, and Hamming loss; TF-IDF is slightly higher on macro-F1. The hybrid's gain over DistilBERT is modest. These are experimental results, not proof of broader generalization.

A second experiment tuned one threshold per emotion on validation F1. Labels with fewer than 20 positive validation examples used the global 0.35 fallback. Held-out test results:

| Hybrid threshold strategy | Micro-F1 | Macro-F1 | Weighted-F1 | Subset accuracy | Hamming loss |
|---|---:|---:|---:|---:|---:|
| Global threshold 0.35 | 0.603192 | 0.446158 | 0.584440 | 0.440759 | 0.033872 |
| Per-emotion thresholds | 0.591772 | 0.470119 | 0.594208 | 0.390639 | 0.038333 |

Per-emotion thresholds improved macro-F1 and weighted-F1, while the global threshold performed better on micro-F1, exact-set accuracy, and Hamming loss. The eight-sentence demo comparison is qualitative only. In validation, Joy F1 changed from 0.582 at global 0.35 to 0.592 at per-label 0.30; this recovered 10 more true positives but added 18 false positives (precision 0.577 to 0.547; recall 0.587 to 0.645). Grief, pride, and relief had only 13, 15, and 18 validation positives, used the 0.35 fallback, and still had zero test F1. Thresholding did not resolve these rare-label errors.

The live app remains on TF-IDF Logistic Regression. DistilBERT and the hybrid were evaluated but not deployed: transformer inference needs additional integration, and the Render free plan has 512 MB RAM while DistilBERT weights alone are about 268 MB before runtime overhead. Memory and latency have not been measured on Render. Full metrics are in `artifacts/metrics.json`; experiment code and validation review cells are in `transformer_comparison_goemotions_kaggle.ipynb`.

DistilBERT was fine-tuned for three epochs on a Kaggle Tesla T4. Its standalone fixed-threshold results use 0.50; the tuned comparison uses thresholds selected on validation data. These scores are not calibrated certainty about a person's feelings. The live model still uses TF-IDF; no DistilBERT or hybrid model has been deployed.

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

GoEmotions contains English Reddit comments with subjective annotations. Results come from one fixed split and one transformer training run; there are no confidence intervals or cross-domain evaluation. Per-label thresholds can overfit validation data, especially for rare emotions, and the blended scores are not calibrated probabilities. Grief, pride, and relief remained at zero F1 in the per-emotion test report. The app can miss context, sarcasm, slang, cultural differences, and multilingual text. Do not use outputs for high-impact decisions. The hybrid has not been checked for deployment memory or latency.

## References

- Google Research, [GoEmotions dataset README](https://github.com/google-research/google-research/blob/master/goemotions/README.md)
- Demszky et al. (2020), [GoEmotions: A Dataset of Fine-Grained Emotions](https://aclanthology.org/2020.acl-main.372/)
- Scikit-learn docs: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [OneVsRestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.multiclass.OneVsRestClassifier.html), and [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
