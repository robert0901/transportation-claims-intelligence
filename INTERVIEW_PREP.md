# Interview preparation — Reserv-oriented independent case study

## 90-second walkthrough (adapt after you run it)
I wanted to explore how a claims analytics team could make unstructured transportation claim narratives useful for reporting and analyst review. I used an AI-assisted synthetic prototype to build a reproducible Python pipeline, validated claim-level financial balances, compared keyword rules against TF-IDF and logistic regression, and evaluated on unseen narrative template families. I separated the scoring queue from the labeled evaluation data and retained uncertain predictions as unclassified. The model did not dominate the baseline across all metrics, and coverage dropped on new narrative wording, so I would not deploy it without better labels, representative real data and threshold calibration. The enriched claims can be loaded into PostgreSQL for severity and operational reporting.

## Learn these before presenting
1. Pandas: inspect dataframe shape, dtypes, missing values, groupby, filtering, joins, assertions.
2. TF-IDF: term frequency weighted by inverse document frequency; converts text to sparse numeric features; bigrams capture local context, not full meaning.
3. Logistic regression: learns linear class scores from features; outputs relative model probabilities; scores are not automatically calibrated. The five classes are mutually exclusive in this simplified task.
4. Precision: of predicted class cases, how many correct? Recall: of actual class cases, how many detected? F1: harmonic mean. Macro F1 weights each class equally, unlike accuracy. Explain baseline abstentions.
5. Leakage: fit vocabulary and weights only on training; avoid duplicate template families; don't use post-loss financial outcomes or labels as text features. Exact-overlap removal looks at holdout text only; in production decide grouping before final test.
6. Threshold trade-off: coverage versus accuracy; our fixed cutoff is illustrative, and scoring queue coverage is much lower than holdout coverage. Need a separate calibration set, not the final test.
7. SQL: group by predicted/reported category; reconcile sums and counts; retain unclassified; distinguish severity from exposure-based frequency.

## Study session (about 4 hours; optional SQL adds 30–45 min)
- 30 min: extract, run, inspect raw dataset and validation checks.
- 60 min: work through notebook and trace TF-IDF → classification → confusion matrix.
- 45 min: inspect five correct, five incorrect and five abstained cases; explain why.
- 45 min: study financial summary, threshold/coverage and baseline tradeoffs; draft your own business findings.
- 30 min: rehearse explaining design and limitations aloud.
- 30 min: personalize README and publish if comfortable; accurately describe AI assistance and what you personally verified.

Do not claim this is a Reserv assignment, actual claims data, or independently authored work. Demonstrate what you understand and can modify.
