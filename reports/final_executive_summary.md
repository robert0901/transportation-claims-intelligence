# Transportation Claims Intelligence
## Final executive summary — synthetic proof of concept

### Objective
Test whether unstructured transportation claims narratives can be converted into accident-category recommendations for insurance reporting and human review. The project is independent, AI-assisted and uses no real claims or proprietary data.

### Approach
A reproducible Python pipeline generated 10,000 synthetic claims and validated claim identifiers, financial balances and label integrity. After removing 635 overlapping training narratives, 5,793 training claims were used to fit a supervised classifier. The project evaluated 1,570 labeled validation claims and separately scored 2,002 claims with withheld labels.

The initial word-level TF-IDF and logistic regression model was compared against a regex baseline, then extended with character-level TF-IDF and optional balanced class weights. Model selection focused on selective classification: maximize accepted coverage subject to an observed accepted-accuracy target, rather than force a label on every record. The selected model uses word and character TF-IDF, logistic regression without class weighting, and a 0.54 model-score cutoff.

### Findings

| Measure | Result |
|---|---:|
| Overall validation accuracy / macro F1 | 70.51% / 0.7003 |
| Accepted validation accuracy / coverage | 100% (919 of 919) / 58.54% |
| Scoring claims assigned a category | 809 of 2,002 (40.41%) |
| Scoring claims unclassified | 1,193 |
| Human review flags | 1,649 (82.37%) |
| Total synthetic incurred loss | $70,602,490.70 |
| Incurred assigned a category | $25,761,644.64 |
| Incurred unclassified | $44,840,846.06 |
| Financial reconciliation variance | $0.00 |

Compared with optimized V1, V2 increased accepted validation classifications from 806 to 919 (+14.0%), with zero observed errors among those accepted predictions, and increased unlabeled scoring classifications from 524 to 809 (+54.4%). Relative to the original V1 prototype configuration (0.65 cutoff), scoring classifications increased from 315 to 809 and human review flags fell from 1,860 to 1,649 (211 fewer flags, 11.3%). These are synthetic workflow measures, not established accuracy improvements or labor savings.

The baseline had higher macro F1 than V2 (0.7559 vs. 0.7003), although V2 had higher overall accuracy (70.51% vs. 56.50%). Baseline abstention and forced model predictions differ, so both metrics must be interpreted carefully.

### Challenge testing and risks
A 14-example manually authored challenge set revealed one incorrect accepted prediction, two unnecessary abstentions, seven correct accepted classifications and four appropriate abstentions. Accepted accuracy was 87.5% (7/8), and all four ambiguous examples were rejected. This is a qualitative stress test, not representative independent validation. The same validation set was used for selecting the model and cutoff; scoring labels were withheld, and confidence scores are not calibrated.

### Implementation and assurance
The selected V2 pipeline was executed locally and all four automated tests passed. The 2,002 enriched scoring claims were upserted into a dedicated PostgreSQL schema. The user confirmed SQL financial reconciliation, classification integrity and human-review validation passed, and executive/accident-category reporting views were created. Review rules use model score, injury mentions/unknowns and current incurred exposure; they are illustrative, not adjudication decisions.

### Recommendation
Treat this as a promising assistive analytics prototype, not a production classifier. Obtain authorized, de-identified real narratives and independently reviewed labels; evaluate on a fresh temporal/client-based test population; assess calibration, per-category performance and review capacity; and monitor overrides and distribution changes. Maintain human confirmation and versioned prediction records before considering wider use.

The synthetic financial distributions are designed assumptions, not actual insurance loss patterns. No exposure-based frequency, claim development or real-world model performance is established.
