# Transportation Claims Intelligence

An independent, AI-assisted portfolio project demonstrating how Python, natural language processing (NLP), PostgreSQL and SQL reporting can turn unstructured commercial transportation claims narratives into structured accident-category recommendations and review queues. This is not an official Reserv assignment or a production system. All claims and financial values are synthetic.

## Business objective

Claims narratives may contain accident details that are missing from structured fields. The prototype tests whether narrative classification can support loss reporting and prioritization of human review without forcing a category onto every claim. It does not determine coverage, liability, medical outcomes or settlements.

## Results

| Metric | V1 original | V1 optimized | V2 selected |
|---|---:|---:|---:|
| Model-score cutoff | 0.65 | 0.52 | 0.54 |
| Overall validation accuracy | 71.27% | 71.27% | 70.51% |
| Validation macro F1 | 0.7050 | 0.7050 | 0.7003 |
| Validation coverage | 40.32% | 51.34% | 58.54% |
| Accepted validation accuracy | 100% | 100% | 100% |
| Scoring claims assigned a category | 315 | 524 | 809 |
| Unlabeled scoring coverage | 15.73% | 26.17% | 40.41% |
| Scoring incurred assigned a category | $10.40M | $20.78M | $25.76M |

V2 assigned categories to 285 additional scoring claims relative to optimized V1 (+54.4%); compared with the original pipeline, it assigned 494 additional claims (+156.8%). These are coverage improvements, not verified scoring accuracy improvements. The selected model accepted 919 of 1,570 validation claims with no observed errors; validation was reused for model and cutoff selection, so these results are not independent test estimates.

A separate 14-example manually authored challenge test produced 7 correct accepted classifications, 4 appropriate abstentions, 2 unnecessary abstentions and 1 incorrect acceptance (87.5% accepted accuracy, 8 accepted examples). This exposed limits in generalization despite strong validation results.

The final local pipeline processed 10,000 synthetic records, passed 4 automated tests, upserted 2,002 scoring records into PostgreSQL, and passed the reported SQL reconciliation and classification checks. The scoring portfolio contains $70,602,490.70 in synthetic incurred losses. Human review flags declined from 1,860 to 1,649 under the illustrative policy; that is not a measured labor saving.

## Architecture

```mermaid
flowchart TD
    A[10,000 synthetic claims] --> B[Python data quality validation]
    B --> C[Training and validation]
    C --> D[Word and character TF-IDF]
    D --> E[Logistic regression]
    E --> F[Score 2,002 unlabeled claims]
    F --> G[Acceptance threshold and review rules]
    G --> H[Enriched claims CSV]
    H --> I[PostgreSQL upsert]
    I --> J[SQL validation and reporting views]
    C --> K[Model evaluation and experiments]
```

## Modeling methodology

The generator creates five accident categories: rear-end, lane change, intersection, backing and rollover. The data is split by narrative template family into 6,428 original training rows, 1,570 validation rows and 2,002 unlabeled scoring rows. Removing 635 exact narrative overlaps from training leaves 5,793 training rows. The vectorizers are fitted only on training text. This reduces, but does not eliminate, synthetic-template leakage and memorization risks.

Three statistical configurations were evaluated: V1 (word TF-IDF), V2 (word and character TF-IDF) and V2 with balanced class weights. All use logistic regression. The selected configuration combines word unigrams/bigrams and character-within-word n-grams of length 3–5 with `FeatureUnion`, without class weighting. The acceptance cutoff is 0.54. Model scores are not calibrated probabilities of correctness.

A regex baseline that can abstain provides a comparison: 56.50% overall validation accuracy and 0.7559 macro F1, versus 70.51% and 0.7003 for selected V2. Macro F1 covers the five target classes; baseline abstentions are incorrect for accuracy and contribute false negatives for F1. This means ML is not superior on every metric. Models were compared across coverage and accepted-accuracy trade-offs, not solely overall accuracy.

## Operational logic

- Assign the predicted accident category only if the maximum model score is at least 0.54; otherwise report `unclassified`.
- Flag additional human review if the score is below 0.54, injury is mentioned or unknown, or current incurred loss is at least $50,000.
- Preserve review reasons and underlying predictions for inspection. Standard review is not automatic adjudication.
- Financial values are used for reporting and snapshot-based review, not as inputs to the narrative classifier.

## Repository guide

| Path | Purpose |
|---|---|
| `run.py` | Regenerate data and run the analytical pipeline |
| `src/generate_claims.py` | Generate deterministic synthetic claims |
| `src/pipeline.py` | Validate, train, evaluate, score and report |
| `experiment.py` | V1/V2 comparison, threshold search, scoring and challenge tests |
| `src/load_postgres.py` | Load scoring output using PostgreSQL upserts |
| `sql/create_tables.sql` | Schema and table DDL |
| `sql/data_validation.sql` | SQL data quality checks; use the selected 0.54 cutoff |
| `sql/claims_analysis.sql` | Analytical SQL queries |
| `sql/reporting_views.sql` | Reusable executive and accident-category views |
| `tests/` | Automated tests |
| `reports/final_executive_summary.md` | Final case study findings |
| `reports/` | Generated metrics, predictions, summaries and charts |
| `notebooks/01_claims_walkthrough.ipynb` | Original V1 walkthrough; historical reference unless updated |

## Reproduce the project

Python 3.10+ recommended. From the project root, in an existing Python environment or activated virtual environment:

```bash
python -m pip install -r requirements.txt
python run.py
python -m unittest discover -s tests -v
python experiment.py
```

`run.py` regenerates the synthetic dataset and the main reports using seed 42. Library-version differences can affect model scores. The V1 model builder is retained for experiment comparisons. `reports/executive_summary.md` is generated by the pipeline; the final narrative is maintained separately at `reports/final_executive_summary.md`.

### PostgreSQL (local development)

Create a dedicated database named `transportation_claims`. Install the driver:

```powershell
python -m pip install "psycopg[binary]>=3.1,<4"
$env:CLAIMS_DB_DSN = "host=localhost port=5432 dbname=transportation_claims user=postgres"
$env:PGPASSWORD = [System.Net.NetworkCredential]::new("", (Read-Host "PostgreSQL password" -AsSecureString)).Password
python src/load_postgres.py
Remove-Item Env:PGPASSWORD
```

Run the SQL validation, analytical queries and reporting views in pgAdmin. Verify 2,002 unique claims and $70,602,490.70 in incurred losses, with zero financial reconciliation variance. The loader upserts by claim ID and retains unrelated records; use a clean project database. Do not commit passwords or connection secrets.

## Financial definitions and limitations

Incurred loss = paid loss + outstanding reserve under the synthetic definitions. Severity = average incurred per claim. The scoring data is one financial snapshot per claim. No exposure denominator or valuation history is available, so exposure-adjusted frequency and loss development cannot be measured. Simulated severity, injury rates and category proportions are generator assumptions, not industry benchmarks.

The model relies on lexical features rather than full semantic understanding. The challenge set is small and manually authored; the unlabeled scoring population cannot establish accuracy. The model is not production-ready. Next steps include real authorized de-identified narratives, independently reviewed labels, an untouched temporal/client-based test set, calibration, monitoring of coverage and human overrides, and model-version metadata. Any deployment should begin with assisted coding and human verification.

## Technology and contribution

Python, pandas, NumPy, scikit-learn, matplotlib, regular expressions, PostgreSQL, psycopg, SQL and unittest. Initial code was AI-assisted; the project was run locally, evaluated iteratively, modified to integrate V2, loaded into PostgreSQL and validated. No production deployment or actual insurer outcome is claimed.
