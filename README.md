# Movie Review Sentiment Analysis

**Team:** Mohammad Hassanpour ([@mohassan99](https://github.com/mohassan99)) · Jason Young · Unnati Narang (Fall 2022)

---

## Overview

Binary sentiment classifier for 50,000 IMDB movie reviews using **lasso logistic regression** on a bag-of-words document-term matrix (DTM). The main work is building a compact vocabulary (under 1,000 terms) that still separates positive from negative reviews.

**Result:** area under the ROC curve (AUC) of 0.961–0.966 across five train/test splits, with run times under 3 minutes per split.

---

## Methods

### Vocabulary construction (`buildVocab.Rmd`)
- Strip HTML tags, lowercase and tokenize all reviews with `text2vec`; remove English stop words.
- Build 1- to 4-word n-grams, then prune: at least 10 occurrences, in at least 0.1% and at most 80% of reviews.
- Fit a lasso logistic regression (`glmnet`, `alpha = 1`) on the full DTM and keep the terms with non-zero coefficients at the largest model with fewer than 1,000 terms. The result, 915 terms, is saved to `myvocab.txt`.

### Classification (`mymain.R`)
- Build training and test DTMs over the saved vocabulary (terms of one to three words, matching the 915-term list).
- Fit lasso logistic regression on the training DTM and predict test-review probabilities at the smallest λ on the fitted path.
- Write predictions to `mysubmission.txt`.

### Evaluation
- `gen5sets.R` builds the five train/test splits; `eval.R` scores predictions by AUC with `pROC`.

---

## Repository structure

```
├── Data & Code/
│   ├── buildVocab.Rmd / .html / .md   # Vocabulary construction (source and rendered)
│   ├── myvocab.txt                    # Final 915-term vocabulary
│   ├── mymain.R                       # Train and predict
│   ├── gen5sets.R                     # Five train/test splits
│   ├── eval.R                         # AUC evaluation
│   └── Report - Project 3.pdf         # Team report
└── README.md
```

Review data is not included.

---

## Tech stack

`R` · `text2vec` · `glmnet` · `stopwords` · `slam` · `pROC`
