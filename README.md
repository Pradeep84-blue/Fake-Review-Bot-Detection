# Fake Review & Bot Detection System

An end-to-end NLP and machine learning project combining **supervised review-level deception classification** (trained on the Ott Deceptive Hotel Review Corpus) with **unsupervised reviewer-level suspicious behaviour detection** (analysed on Amazon Electronics Reviews 2023), complete with per-review feature explanations and a Streamlit interface.

## Datasets & Scope
- **Ott Deceptive Opinion Spam Corpus (1,596 reviews):** Labelled `truthful` (0) and `deceptive` (1) hotel reviews used for supervised deception classification.
- **Amazon Reviews 2023 — Electronics (49,991-row cleaned sample):** Unlabelled product reviews (`user_id`, `rating`, `timestamp`, `text`) used for reviewer profiling, burst detection, and duplicate/near-duplicate analysis.

> **Important Distinction:** Deception predictions come from the hotel-trained text classifier, while Amazon reviewer flags highlight *suspicious behavioural patterns* (such as single-day bursts, zero rating variance, or duplicate text) rather than ground-truth bot labels.

## Approach & Results
- Features: 22 engineered numerical features (text structure, VADER sentiment, and linguistic/pronoun/readability features) combined with TF-IDF unigrams + bigrams and leak-free Chi-Square (`SelectKBest`, `k=1000`) feature selection.
- **Models Compared (80/20 stratified split):**
  - **Linear SVM (`LinearSVC`):** 0.8719 Accuracy | 0.8563 Precision | 0.8938 Recall | 0.8746 F1
  - **Logistic Regression:** 0.8438 Accuracy | 0.8274 Precision | 0.8688 Recall | 0.8476 F1
  - **Random Forest:** 0.8344 Accuracy | 0.8242 Precision | 0.8500 Recall | 0.8369 F1
- **Validation & Explainability:** Includes hotel-grouped evaluation (`GroupShuffleSplit`) to check unseen-hotel generalization, plus global and per-review SVM feature-contribution explanations.

 Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
