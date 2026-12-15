from src.generate_claims import generate, ROOT
from src.pipeline import run
if __name__ == '__main__':
    (ROOT/'data').mkdir(exist_ok=True)
    generate().to_csv(ROOT/'data/claims_raw.csv',index=False)
    run()
