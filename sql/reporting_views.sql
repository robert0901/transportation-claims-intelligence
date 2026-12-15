-- Recreate the two reporting views established in the local PostgreSQL database.
CREATE OR REPLACE VIEW transport_claims.vw_executive_kpis AS
SELECT
    COUNT(*) AS total_claims,
    SUM(paid_loss) AS total_paid,
    SUM(outstanding_reserve) AS total_reserves,
    SUM(incurred_loss) AS total_incurred,
    ROUND(AVG(incurred_loss), 2) AS avg_severity,
    COUNT(*) FILTER (WHERE reported_category <> 'unclassified') AS classified_claims,
    COUNT(*) FILTER (WHERE reported_category = 'unclassified') AS unclassified_claims,
    ROUND(100.0 * COUNT(*) FILTER (WHERE reported_category <> 'unclassified') / NULLIF(COUNT(*), 0), 2) AS classification_coverage_pct,
    COUNT(*) FILTER (WHERE review_priority = 'human_review') AS human_review_claims,
    ROUND(100.0 * COUNT(*) FILTER (WHERE review_priority = 'human_review') / NULLIF(COUNT(*), 0), 2) AS human_review_pct
FROM transport_claims.enriched_claims;

CREATE OR REPLACE VIEW transport_claims.vw_accident_analysis AS
SELECT
    reported_category,
    COUNT(*) AS claim_count,
    SUM(paid_loss) AS total_paid,
    SUM(outstanding_reserve) AS total_reserves,
    SUM(incurred_loss) AS total_incurred,
    ROUND(AVG(incurred_loss), 2) AS avg_severity,
    ROUND(AVG(model_score)::numeric, 4) AS avg_model_score,
    COUNT(*) FILTER (WHERE review_priority = 'human_review') AS human_review_count,
    ROUND(100.0 * SUM(incurred_loss) / NULLIF(SUM(SUM(incurred_loss)) OVER (), 0), 2) AS pct_total_incurred
FROM transport_claims.enriched_claims
GROUP BY reported_category;
