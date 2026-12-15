-- Optional PostgreSQL extension. Dedicated schema, no changes to hospitality project.
CREATE SCHEMA IF NOT EXISTS transport_claims;
CREATE TABLE IF NOT EXISTS transport_claims.enriched_claims (
    claim_id text PRIMARY KEY,
    loss_date date NOT NULL,
    vehicle_type text NOT NULL,
    claim_status text NOT NULL CHECK (claim_status IN ('open','closed')),
    paid_loss numeric(14,2) NOT NULL CHECK (paid_loss >= 0),
    outstanding_reserve numeric(14,2) NOT NULL CHECK (outstanding_reserve >= 0),
    incurred_loss numeric(14,2) NOT NULL CHECK (incurred_loss = paid_loss + outstanding_reserve),
    narrative text NOT NULL,
    predicted_accident_type text NOT NULL CHECK (predicted_accident_type IN ('backing','intersection','lane_change','rear_end','rollover')),
    model_score double precision NOT NULL CHECK (model_score BETWEEN 0 AND 1),
    injury_signal text NOT NULL CHECK (injury_signal IN ('mentioned','negative_mention','unknown')),
    reported_category text NOT NULL CHECK (reported_category IN ('backing','intersection','lane_change','rear_end','rollover','unclassified')),
    review_priority text NOT NULL CHECK (review_priority IN ('human_review','standard_review')),
    review_reason text NOT NULL,
    CHECK (claim_status <> 'closed' OR outstanding_reserve = 0)
);
