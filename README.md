# TruthLens: AI-Powered Fake News Detection

Fake news classifier (TF-IDF + Logistic Regression vs fine-tuned DistilBERT), built to test one question: does the model detect fake news, or just the writing style of its training sources?

## Results

| Model | Trained on | Tested on | Accuracy | F1 |
|---|---|---|---|---|
| TF-IDF + LogReg (raw text) | ISOT | ISOT | 98.6% | 98.7% |
| TF-IDF + LogReg (all "Reuters" removed) | ISOT | ISOT | 97.8% | 97.9% |
| DistilBERT | ISOT | ISOT | 99.6% | 99.6% |
| DistilBERT | ISOT | McIntire (unseen source) | 48.2% | 40.1% |
| DistilBERT | ISOT + McIntire | McIntire (same outlets) | 96.4% | 96.3% |
| DistilBERT | ISOT + McIntire | Jruvika (unseen source) | 77.1% | 81.9% |

## Datasets

- **ISOT** (Kaggle "Fake and Real News"): 44,898 articles.
- **McIntire** "Fake or Real News": 6,289 articles after filtering.
- **Jruvika** (Kaggle "Fake News Detection"): 3,947 articles after filtering. Labels remapped to fake = 1, real = 0 in all datasets.
- Splits: 70/10/20 (train/validation/test), stratified, seed 42.

## Findings

- **ISOT leaks the label.** `subject` never overlaps between classes, and 99.8% of real articles contain "Reuters" (1.3% of fake), mostly as a `CITY (Reuters) -` prefix.
- **Removing the shortcut isn't enough.** Removing every "Reuters" mention cost only 1 point. The top model words were source style (`said`, weekdays, `told`, `featured`, `getty`), not claims.
- **It doesn't generalize.** The ISOT-only model fell to 48.2% on McIntire, labeling 63% of articles "real" and catching only 35% of fake ones. It flagged mainstream reporting as fake and polished opinion pieces as real.
- **Mixing sources helps, partly.** The mixed model reached 77.1% on the unseen Jruvika set. It catches 96% of fake articles but flags about 45% of real ones as fake.

## What I want to improve

- Train on many more sources, so the model can't rely on the style of one outlet.
- Test on outlets the model has never seen.
- Add a small Streamlit interface once it generalizes better.