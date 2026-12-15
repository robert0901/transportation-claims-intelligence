-- 1. Loss drivers, retaining unclassified records.
SELECT reported_category, count(*) AS claim_count,
       sum(incurred_loss) AS total_incurred,
       round(avg(incurred_loss),2) AS avg_severity,
       sum(outstanding_reserve) AS outstanding_reserves,
       count(*) FILTER (WHERE review_priority='human_review') AS review_count
FROM transport_claims.enriched_claims
GROUP BY reported_category ORDER BY total_incurred DESC;

-- 2. Analyst queue: illustrative review reasons, not automated decisions.
SELECT review_reason, count(*) AS claims, sum(incurred_loss) AS incurred
FROM transport_claims.enriched_claims
WHERE review_priority='human_review'
GROUP BY review_reason ORDER BY claims DESC;

-- 3. Loss month cohort (current snapshot, not historical development).
SELECT date_trunc('month',loss_date)::date AS loss_month,
       count(*) AS claims, sum(incurred_loss) AS incurred,
       round(avg(incurred_loss),2) AS avg_severity
FROM transport_claims.enriched_claims GROUP BY 1 ORDER BY 1;

-- 4. Share of claims classified vs. abstained.
SELECT count(*) AS scoring_claims,
       round(100.0 * count(*) FILTER (WHERE reported_category <> 'unclassified') / NULLIF(count(*),0),2) AS classified_pct
FROM transport_claims.enriched_claims;
