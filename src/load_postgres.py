"""Optional; run only against your own development database. Upserts by claim ID."""
import os
from pathlib import Path
import csv
import psycopg
ROOT=Path(__file__).resolve().parents[1]
COLS=['claim_id','loss_date','vehicle_type','claim_status','paid_loss','outstanding_reserve','incurred_loss','narrative','predicted_accident_type','model_score','injury_signal','reported_category','review_priority','review_reason']
def main():
    dsn=os.environ.get('CLAIMS_DB_DSN')
    if not dsn: raise SystemExit('Set CLAIMS_DB_DSN to your local PostgreSQL connection string first.')
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            # Two DDL statements, run separately for portability.
            for stmt in (ROOT/'sql/create_tables.sql').read_text().split(';'):
                if stmt.strip(): cur.execute(stmt)
            query=f"INSERT INTO transport_claims.enriched_claims ({','.join(COLS)}) VALUES ({','.join(['%s']*len(COLS))}) ON CONFLICT (claim_id) DO UPDATE SET "+','.join(f'{c}=EXCLUDED.{c}' for c in COLS[1:])
            with (ROOT/'data/claims_enriched.csv').open(newline='',encoding='utf-8') as f:
                rows=list(csv.DictReader(f)); cur.executemany(query,[[r[c] for c in COLS] for r in rows])
            cur.execute('SELECT count(*), sum(incurred_loss) FROM transport_claims.enriched_claims'); print('Database totals:',cur.fetchone())
    print(f'Upserted {len(rows)} rows. Existing unrelated claim IDs are retained.')
if __name__=='__main__': main()
