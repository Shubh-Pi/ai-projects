# Study Guide: Emotion Detection from Text

Use this guide to learn the project well enough to explain it, run it, and answer follow-up questions. Read it beside the source files. The notebook and code are the source of truth for implementation details; the printed metrics are from the saved run in `artifacts/metrics.json`.

## 1. A clear 30-second explanation

> Our project detects emotions in short English text. We use the simplified GoEmotions dataset, which has 27 emotion categories plus neutral and permits multiple labels per comment. We clean the text, convert it into TF-IDF word and phrase features, then compare a One-vs-Rest Multinomial Naive Bayes baseline with a class-weighted One-vs-Rest Logistic Regression model. The Flask app shows each emotion score that crosses a selected threshold. On our held-out test split, Logistic Regression reached 0.503 micro-F1 at the 0.50 threshold. These scores describe patterns in the dataset; they do not reveal a person's true feelings.

## 2. System flow

```mermaid
flowchart LR
  A[GoEmotions train comments] --> B[Clean text]
  B --> C[Fit TF-IDF vocabulary]
  C --> D[28 binary classifiers]
  E[Label ID lists] --> F[28-column multi-hot targets]
  F --> D
  G[Held-out test comments] --> H[Same cleaner and fitted TF-IDF]
  H --> I[Independent score for each label]
  D --> I
  I --> J[Metrics and saved model]
  K[User text in Flask] --> B2[Same cleaner]
  B2 --> H2[Saved TF-IDF]
  H2 --> I2[Saved classifiers]
  I2 --> L[Display labels above threshold]
```

**Training** learns a text vocabulary and model weights from the training split. **Inference** must reuse both the exact cleaner and the fitted vocabulary. Refitting TF-IDF on a user's sentence would make its feature positions inconsistent with model training.

## 3. Core terms

### Emotion classification versus sentiment

Sentiment often means positive, negative, or neutral. This project predicts finer categories such as gratitude, annoyance, fear, remorse, and joy. It does not just decide whether text is positive or negative.

### Multiclass versus multilabel

- **Multiclass:** exactly one class is chosen, such as one of sadness, joy, or fear.
- **Multilabel:** any number of labels can be active together. “I got the opportunity! I’m grateful and excited” may express gratitude and excitement.

GoEmotions has these 28 targets: **admiration, amusement, anger, annoyance, approval, caring, confusion, curiosity, desire, disappointment, disapproval, disgust, embarrassment, excitement, fear, gratitude, grief, joy, love, nervousness, optimism, pride, realization, relief, remorse, sadness, surprise, neutral**.

### Multi-hot encoding

The dataset stores labels as a list of integer IDs. `MultiLabelBinarizer` turns that list into one 0/1 column per label. For a tiny example with labels `[joy, gratitude, excitement]`, the target vector has `1` in those three columns and `0` in the other 25. `MultiLabelBinarizer` keeps the column order fixed so each classifier and label name stay aligned.

### Train, validation, and test

The simplified data splits contain **43,410 train**, **5,426 validation**, and **5,427 test** comments. Training data fits the vocabulary and model. Validation is available for tuning choices such as the score threshold; this run reports a fixed 0.50 threshold and does not use validation to tune it. Test data measures final held-out performance and is not used to fit the model.

## 4. Dataset and preparation decisions

The dataset is English Reddit comments with three columns:

- `text`: the comment sent through the model.
- `labels`: a list of integer emotion IDs, which becomes a 28-value multi-hot target.
- `id`: the dataset record identifier; it is not a model feature.

The shared `clean_text` function lowercases, removes URLs, removes punctuation, and collapses repeated whitespace. Stop words are kept; there is no stemming or lemmatization. This is the preparation actually used by both training and the web app. Consistency matters: training and live input must be cleaned the same way.

The notebook's EDA counts how often each label appears and how many labels each comment has. Uneven label counts mean some emotions are much harder to learn. That is why one overall accuracy figure would not tell the whole story.

## 5. Why these features and models?

### TF-IDF

A computer model needs numeric input. TF-IDF assigns a weight to each word or phrase, emphasizing terms that occur in a comment but are less common across the dataset. This project uses:

- **Unigrams:** individual words.
- **Bigrams:** two neighboring words, which can capture short phrases.
- `min_df=2`: discard terms occurring in only one training comment.
- `max_features=80000`: cap the vocabulary size.
- `sublinear_tf=True`: reduce the effect of repeatedly using the same term.

The vectorizer is fitted only on training text. Its output is a sparse matrix: most possible word features are zero for any one comment, so storing only nonzero values saves memory.

### One-vs-Rest (OvR)

OvR trains one binary classifier per label: “is this label present?” versus “is it absent?” There are 28 such classifiers. Each returns a score for its label, independently of the other 27. At inference, all scores meeting the threshold are returned, so the result can contain multiple emotions or none.

### Baseline: Multinomial Naive Bayes

Naive Bayes is a common, fast text-classification baseline. It estimates label likelihoods from feature counts under a simplifying assumption that features are conditionally independent. In this project it is wrapped in OvR so it can handle multi-label targets. We use the same TF-IDF features, test examples, and 0.50 threshold as the final model.

### Final model: Logistic Regression

Despite its name, Logistic Regression is a classifier. It learns feature weights and produces a score for each label. `class_weight="balanced"` gives more influence to rare labels during fitting. `max_iter=1000` allows enough optimization steps; `solver="liblinear"` fits the individual binary tasks; `random_state=42` supports reproducibility. The run uses one worker (`n_jobs=1`) for consistent behavior in this Windows environment.

The final model was selected because it substantially outperformed this baseline on micro-F1, macro-F1, and exact-set accuracy at the same threshold. It is still a classical baseline, not a state-of-the-art language model.

## 6. Threshold and displayed scores

Each classifier produces a score from 0 to 1. The app compares each score with a threshold (default 0.50): if score ≥ threshold, that label is shown. Lowering the threshold generally returns more labels and may increase recall while also adding false positives. Raising it generally returns fewer labels and may increase precision while missing more true labels.

The UI offers 0.30, 0.40, 0.50, and 0.60. The server also bounds a submitted value to 0.10–0.90 and falls back to 0.50 if parsing fails. These scores are **not calibrated certainty** and do not measure a person's internal emotional state.

## 7. How to read the measured results

The results below use the 5,427-comment test split and fixed 0.50 threshold:

| Metric | Naive Bayes baseline | Logistic Regression final |
|---|---:|---:|
| Micro-F1 | 0.045 | 0.503 |
| Macro-F1 | 0.017 | 0.443 |
| Weighted-F1 | 0.042 | 0.527 |
| Subset accuracy | 0.024 | 0.248 |
| Hamming loss | 0.041 | 0.055 |

- **Precision** = correct positive predictions / all positive predictions.
- **Recall** = correct positive predictions / all true positives in the data.
- **F1** is the harmonic mean of precision and recall.
- **Micro-F1** pools true/false positives and negatives across labels before calculating F1; frequent labels have more influence.
- **Macro-F1** calculates F1 for each label, then averages them equally; this exposes weak performance on rare labels.
- **Weighted-F1** averages label F1 values weighted by each label's support.
- **Subset accuracy** counts a comment correct only if its entire predicted label set is an exact match.
- **Hamming loss** is the fraction of all individual label decisions that are wrong; lower is better.

Naive Bayes has lower Hamming loss but much lower F1. In multilabel data, there are many absent label decisions; a model can make many negatives correctly while missing positive emotions. Therefore, discuss Hamming loss alongside F1 rather than claiming the baseline is better overall. The threshold is fixed for this comparison; validation-based threshold tuning is a sensible next step.

For the final model, **gratitude** has the highest per-label F1 (0.884) and **relief** the lowest (0.136). Per-label precision, recall, F1, and support are in `artifacts/classification_report.txt`; TP/FP/FN/TN counts for each label are in `artifacts/per_label_confusion.csv`.

## 8. Code walkthrough by file

### `preprocessing.py`

- Imports Python's regular-expression module.
- Compiles three patterns once: one for `http://`, `https://`, and `www.` links; one for punctuation; one for repeated whitespace.
- `clean_text(text)` first converts `None` to an empty string and any other value to text, then lowercases it.
- It replaces URLs with a space, removes punctuation by replacing it with spaces, collapses whitespace to one space, and trims the ends.
- This module is imported by training and Flask so they cannot silently use different cleaning rules.

### `train_model.py`

1. Imports CSV/JSON/path utilities, `joblib`, Hugging Face `datasets`, and the scikit-learn vectorizers, classifiers, binarizer, and metrics.
2. `BASE_DIR` finds the folder containing the script; `ARTIFACT_DIR` points to its `artifacts` subfolder and creates it if needed.
3. `THRESHOLD` is the shared 0.50 evaluation cutoff. `DATASET_ID` names the simplified GoEmotions dataset.
4. `score_model(y_true, scores, labels)` changes scores into 0/1 predictions at the threshold. It computes micro, macro, and weighted F1, exact-set accuracy, Hamming loss, and per-label precision/recall/F1/support. `zero_division=0` avoids divide-by-zero errors for labels with no predicted positives.
5. `main()` loads the dataset and reads label names from the dataset schema.
6. It creates cleaned train/test text using `clean_text` and uses `MultiLabelBinarizer` to convert lists of label IDs into fixed-width multi-hot matrices.
7. `TfidfVectorizer.fit_transform(train_text)` learns the vocabulary and creates train features. `transform(test_text)` reuses that vocabulary; it does not learn from test data.
8. The baseline fits `OneVsRestClassifier(MultinomialNB())` and calculates one score per label.
9. The final model fits `OneVsRestClassifier(LogisticRegression(...))`, with balanced class weights and fixed settings, then calculates its label scores.
10. The metrics dictionary records the dataset, source columns, split sizes, labels, cleaning/features, threshold, and both models' results.
11. `joblib.dump` saves the fitted vectorizer, final classifier, label order, and threshold together as `emotion_model.joblib`. This prevents the app from needing training data for each prediction.
12. JSON and text reports are written for review. `multilabel_confusion_matrix` gives a separate 2×2 confusion matrix for each label; the code writes each label's true positives, false positives, false negatives, and true negatives to CSV.
13. The final loop prints a compact summary to the terminal.

### `app.py`

- Creates a Flask application and calculates the model file path relative to `app.py`.
- `load_model()` returns `None` when no saved artifact exists. Otherwise, it loads the vectorizer/classifier bundle once and reuses it for later requests; if retraining replaces the file, its modification time triggers a reload.
- The `/` route handles both GET (show the form) and POST (analyze submitted text).
- It trims user input and shows an error for blank text or a missing model.
- It parses and bounds the threshold; malformed or non-finite input falls back to 0.50. The chosen threshold is sent back to the template so the dropdown remains in sync with the shown result.
- It applies the shared `clean_text`, transforms the text with the saved vectorizer, and asks the OvR model for 28 scores.
- It pairs scores with the saved label order, sorts them, selects all above threshold, and keeps the top eight scores for display.
- `render_template` sends the result or error plus the input text and model status to the Jinja HTML template.
- The app starts with Flask debug mode off. It is a local educational demo, not production hosting.

### `templates/index.html`

- HTML defines the page structure and loads `static/style.css` using Flask's `url_for`, which builds the correct static-file URL.
- Jinja expressions such as `{{ text }}` insert data from Flask; `{% if %}` and `{% for %}` control conditional and repeated content.
- The form POSTs text and a threshold to `/`; the textarea caps input at 1,000 characters.
- If a model is missing, the page shows a training instruction; if input is invalid, it shows the corresponding error.
- When results exist, it displays label chips above threshold and a list/bar of the eight highest scores.
- It explicitly describes outputs as estimates, avoiding a claim that the app reads real feelings.

### `static/style.css`

- Defines page colors and type choices with CSS variables.
- Uses a centered responsive shell, header, hero area, form panel, result panel, score bars, and footer.
- Grid and flexbox align labels, bars, buttons, and score values.
- A media query stacks result panels and form/footer controls on narrow screens.
- The Google Fonts import is an optional design enhancement; system fonts are fallbacks if the browser cannot reach Google Fonts.

### `emotion_detection_goemotions.ipynb`

Run cells from top to bottom. It mirrors the workflow in sections: imports, dataset schema, cleaning/multi-hot encoding, EDA, features, baseline and final model, evaluation, sample prediction, and model save. The notebook includes a chart of frequent labels and a count of labels per comment. Its outputs are generated when the student runs the cells; do not present a cell as executed if it has not been run on your machine.

### Requirements and saved artifacts

- `requirements.txt`: packages needed for model training and Flask demo.
- `notebook-requirements.txt`: Jupyter, pandas, and Matplotlib for the notebook.
- `artifacts/emotion_model.joblib`: fitted final model plus fitted vectorizer and label order.
- `artifacts/metrics.json`: dataset/settings and baseline/final metric dictionaries.
- `artifacts/classification_report.txt`: final per-label precision, recall, F1, and support.
- `artifacts/per_label_confusion.csv`: one-versus-rest TP/FP/FN/TN per emotion.

## 9. Questions you may be asked

**Why did you choose GoEmotions?**  
It contains fine-grained emotion labels and allows multiple labels per comment, matching the project goal better than a six-class single-label dataset. It has a standard train/validation/test split.

**What makes this project multilabel?**  
A comment can have several active emotions. The model predicts each of 28 labels independently and the threshold can return multiple labels.

**What does One-vs-Rest mean here?**  
We fit 28 binary classifiers. Each asks whether one particular emotion is present or absent.

**Why TF-IDF?**  
It is fast, understandable, and effective for a classical text baseline. Unigrams represent single words; bigrams retain some short phrase information.

**Why Logistic Regression?**  
It is a lightweight, interpretable, strong sparse-text baseline. In our measured run it substantially outperformed the Naive Bayes baseline on F1 and exact-set accuracy.

**Why use a Naive Bayes baseline?**  
It is a common simple text classifier, fast to train, and gives a comparison point. A baseline helps show whether the final model adds value.

**Why is Naive Bayes Hamming loss lower if its F1 is much worse?**  
Hamming loss counts each of 28 decisions, and most labels are absent for each comment. A model can get many negative decisions right while missing positive labels. F1 focuses on the positive emotion detections, so both views are needed.

**What is class imbalance and how did you address it?**  
Some emotions occur far more often than others. The final Logistic Regression uses `class_weight="balanced"`, which increases the influence of less frequent labels during fitting. Macro-F1 and per-label scores help reveal remaining weakness.

**What does a 0.50 threshold mean?**  
Show every label whose model score is at least 0.50. It is a decision rule, not a guarantee of 50% certainty. A different threshold changes the number of returned labels.

**Why not use accuracy alone?**  
In multilabel classification, subset accuracy is very strict and sparse negative labels can make other accuracy-like values misleading. Micro-F1, macro-F1, weighted-F1, Hamming loss, and per-label results provide complementary views.

**What is the difference between macro and micro F1?**  
Micro pools decisions across all labels, so common labels influence it more. Macro calculates each label's F1 separately and gives every emotion equal weight.

**Did you use the validation split?**  
The split is identified and recorded, but this run fixes the threshold at 0.50 instead of tuning it. The test split is used to report the baseline/final comparison. A next step is choosing thresholds on validation, then freezing them before a single final test evaluation.

**Why not use BERT or a transformer?**  
The project needed a fast, explainable baseline that can train and run on modest hardware. A transformer is a useful extension, but it adds compute and complexity; it should be compared fairly using the same splits and metrics.

**Are the scores calibrated probabilities?**  
They are classifier scores from Logistic Regression. We did not run calibration evaluation, so we avoid treating them as calibrated confidence or certainty about emotion.

**What are the dataset columns?**  
`text` is the comment, `labels` is a list of integer emotion IDs, and `id` is a record identifier. Only cleaned text and the labels are used to fit/evaluate the classifier; the ID is not a feature.

**How did you prevent data leakage?**  
We fit the TF-IDF vocabulary only on training text and transform test text with that fitted vocabulary. Test labels/text are not used to train model weights.

**What are the limitations?**  
The training domain is Reddit, labels are subjective, label frequencies are uneven, OvR models ignore emotion relationships, context and sarcasm are difficult, results are English-only, and scores are not calibrated.

**Is this an official minor project?**  
The WeIntern brief places it in the AI/ML Minor Project track. A college may classify academic credit independently, so use the college's designation for college submissions.

**Is the project deployed?**  
The Flask demo runs locally. It has not been published to a public hosting service. Ask the mentor whether public deployment is expected for this AI/ML assignment.

**What did each teammate contribute?**  
Do not invent other people's contributions. The five presentation roles are a proposed split. State honestly which parts you personally completed, and identify the remaining roles as unassigned until your team confirms them.

## 10. Demo and speaking plan

1. Start the app from the project folder with `python app.py` and open `http://127.0.0.1:5000`.
2. Enter: “I got the opportunity! I'm grateful and excited.” Select 50% and submit.
3. Explain that the app cleans the comment, applies saved TF-IDF, gets 28 label scores, then shows those above threshold. Do not promise a specific label if the model or library versions differ.
4. Change the threshold and explain why the returned set can change.
5. Point out the report and limits: scores are model outputs; not proof of inner feelings.

Suggested five speaker roles: 1) problem and pipeline, 2) GoEmotions, cleaning and EDA, 3) features and both models, 4) evaluation and error analysis, 5) demo and limitations. Everyone should know the main pipeline and headline results, not only their own slides.

## 11. A practical study order

1. Run every notebook cell and describe what it prints or plots.
2. Explain `clean_text`, then trace one comment through TF-IDF and 28 output scores.
3. Read `train_model.py` and explain what each saved artifact is for.
4. Run the app and describe each user-visible control/result.
5. Memorize the baseline/final comparison, metric definitions, and limitations.
6. Practice the questions above aloud. If you cannot explain an answer simply, reopen the relevant code and trace the variables.

Do not memorize answers without understanding them. A good defense is to explain the actual implementation, admit limitations, and distinguish measured facts from possible future improvements.
