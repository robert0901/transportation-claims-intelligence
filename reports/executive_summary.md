# Transportation claims intelligence — synthetic pilot

## Objective
Test whether intake narratives can be transformed into accident categories for analyst review. This is an independent portfolio demonstration, not a Reserv assignment or production evaluation.

## Results
- 5,793 training rows after excluding 635 exact narrative overlaps with holdout; 1,570 holdout claims; 2,002 separate scoring claims.
- Held-out accuracy: 70.5%; macro F1: 0.700. Keyword baseline accuracy: 56.5%; macro F1: 0.756.
- At the illustrative 54% model-score cutoff, holdout classification coverage is 58.5%. Scores are not calibrated probabilities of correctness.
- Scoring queue incurred loss: $70,602,490.70; 1,193 unclassified claims; 1,649 flagged for human review by transparent rules.
- Among classified claims, intersection has the largest aggregate incurred loss ($16,563,254).

## Recommendations
1. Pilot narrative coding as an assistive workflow with adjuster confirmation, especially for low-score and incomplete narratives.
2. Review category-level losses alongside claim counts; no exposure data means claim frequency rates cannot be calculated.
3. Obtain real de-identified, independently labeled intake narratives and test across time, client and adjuster before deployment.

## Limitations
Loss distributions and injury probabilities were intentionally simulated by category, so apparent loss drivers reflect generator assumptions, not empirical insurance findings. Template families are separated and exact train/holdout duplicates removed, but synthetic language is still repetitive. The rule-based injury extractor only recognizes a few phrases and negative mentions are not proof of no injury. Review priority is an illustrative analyst queue, not a coverage, liability, medical or settlement decision. Financial values are a synthetic snapshot and must not be treated as intake-time features; they are used only for downstream reporting and current-snapshot review.
