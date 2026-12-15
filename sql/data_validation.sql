-- Should return zero exceptions.
SELECT claim_id FROM transport_claims.enriched_claims
WHERE incurred_loss <> paid_loss + outstanding_reserve
   OR (claim_status='closed' AND outstanding_reserve<>0)
   OR (model_score<0.65 AND reported_category<>'unclassified')
   OR (model_score>=0.65 AND reported_category<>predicted_accident_type)
   OR (review_priority='standard_review' AND (model_score<0.65 OR injury_signal IN ('mentioned','unknown') OR incurred_loss>=50000));
-- Reconcile to reports/category_summary.csv and executive_summary.md.
SELECT count(*) AS claim_count, sum(incurred_loss) AS total_incurred,
       sum(paid_loss) AS total_paid, sum(outstanding_reserve) AS total_reserve
FROM transport_claims.enriched_claims;
