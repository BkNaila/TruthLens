# TruthLens: AI-Powered Fake News Detection

## Findings so far
- `subject` has completely different values (fake vs real)
- "Reuters" exists in 99.8% of real articles vs only in 1.3% of fake ones, as a 
- `CITY (Reuters) -` prefix that will be removed later 
# TruthLens: AI-Powered Fake News Detection

Fake news classifier: TF-IDF + Logistic Regression vs fine-tuned DistilBERT, with a leakage and cross-dataset evaluation. Work in progress.

| Model | Test set | Accuracy |
|---|---|---|
| TF-IDF + LogReg (raw) | ISOT | 98.6% |
| DistilBERT | ISOT | 99.6% |
| DistilBERT | McIntire (other sources) | 48.2% |