import pandas as pd

df = pd.read_csv("reports/holdout_predictions.csv")

results = []

for threshold in [0.30, 0.40, 0.50, 0.60,
                  0.65, 0.70, 0.80, 0.90]:

    accepted = df[df.model_score >= threshold]

    results.append({
        "threshold": threshold,
        "accepted_claims": len(accepted),
        "coverage": len(accepted) / len(df),
        "accepted_accuracy": (
            accepted.actual == accepted.prediction
        ).mean()
    })

print(pd.DataFrame(results).round(4))