# Presentation plan: five speakers, about 8–10 minutes

The deck gives each person two slides and similar speaking time. Speaker 1 introduces the project on the cover and scope slide; the remaining speakers own two content slides each. Everyone should rehearse the complete workflow and demo.

| Speaker | Slides | Topic and key points |
|---|---|---|
| 1 | 1–2 | Problem, objective, why multi-label prediction, scope and pipeline |
| 2 | 3–4 | GoEmotions, splits, documented cleaning, EDA, multi-hot encoding and TF-IDF |
| 3 | 5–6 | Naive Bayes baseline vs One-vs-Rest Logistic Regression, thresholding and app flow |
| 4 | 7–8 | Baseline vs final metrics, per-label errors and imbalance |
| 5 | 9–10 | Demo, limitations, conclusion and future work |

## Key concepts every presenter should know

- A comment may receive multiple emotion labels; the model predicts each label independently.
- The standard split is 43,410 train, 5,426 validation, and 5,427 test comments.
- Micro-F1 emphasizes frequent labels; macro-F1 treats every label equally.
- Subset accuracy is strict: all labels must match; Hamming loss counts individual wrong label decisions.
- The app threshold controls how many labels are selected. Scores are not calibrated certainty.

At the 0.50 threshold, Naive Bayes baseline vs Logistic Regression final micro-F1 is 0.045 vs 0.503; final macro-F1 is 0.443, weighted-F1 0.527, subset accuracy 0.248, and Hamming loss 0.055. Gratitude has the highest per-label F1 (0.884); relief the lowest (0.136). Speaker 4 should use `artifacts/classification_report.txt`; Speaker 5 runs the app and explains multiple outputs.


