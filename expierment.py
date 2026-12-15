
import pandas as pd


from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.pipeline import build_model, LABELS

df = pd.read_csv("data/claims_raw.csv")

train = df[df.split == "train"].copy()
hold = df[df.split == "holdout"].copy()

train = train[
    ~train.narrative.isin(hold.narrative)
]

X_train = train.narrative
y_train = train.accident_type

X_test = hold.narrative
y_test = hold.accident_type


def build_v2(class_weight=None):

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("character", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True
        ))
    ])

    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=42
        ))
    ])


models = {
    "V1_original": build_model(),
    "V2_word_character": build_v2(),
    "V2_balanced": build_v2("balanced")
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)
    confidence = probabilities.max(axis=1)

    accepted = confidence >= 0.50

    results.append({
        "model": name,
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "macro_f1": f1_score(
            y_test,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0
        ),
        "coverage_at_50": accepted.mean(),
        "accepted_accuracy": (
            accuracy_score(
                y_test[accepted],
                predictions[accepted]
            ) if accepted.any() else None
        )
    })

print(pd.DataFrame(results).round(4).to_string(index=False))
import numpy as np
import matplotlib.pyplot as plt

threshold_results = []

for name, model in models.items():

    predictions = model.predict(X_test)
    confidence = model.predict_proba(X_test).max(axis=1)

    for threshold in np.arange(0.20, 1.00, 0.01):

        accepted = confidence >= threshold

        if not accepted.any():
            continue

        threshold_results.append({
            "model": name,
            "threshold": threshold,
            "coverage": accepted.mean(),
            "accepted_accuracy": accuracy_score(
                y_test[accepted],
                predictions[accepted]
            ),
            "accepted_claims": accepted.sum(),
            "incorrect_accepted": (
                predictions[accepted] != y_test[accepted]
            ).sum()
        })

comparison = pd.DataFrame(threshold_results)

comparison.to_csv(
    "reports/model_threshold_comparison.csv",
    index=False
)

for name, group in comparison.groupby("model"):

    plt.plot(
        group.coverage * 100,
        group.accepted_accuracy * 100,
        label=name
    )

plt.xlabel("Classification Coverage (%)")
plt.ylabel("Accepted Accuracy (%)")
plt.title("Model Coverage vs. Accepted Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/figures/model_comparison.png",
    dpi=150
)

plt.close()

# Maximum coverage at different accuracy targets

for target in [0.95, 0.98, 0.99, 1.00]:

    eligible = comparison[
        comparison.accepted_accuracy >= target
    ]

    best = (
        eligible
        .sort_values("coverage", ascending=False)
        .groupby("model")
        .head(1)
    )

    print(f"\nTarget accuracy: {target:.0%}")

    print(best[[
        "model",
        "threshold",
        "coverage",
        "accepted_accuracy",
        "accepted_claims",
        "incorrect_accepted"
    ]].round(4).to_string(index=False))


# Operational scoring comparison

scoring = df[df.split == "scoring"].copy()

configurations = [
    ("V1_original", 0.52),
    ("V2_word_character", 0.54),
    ("V2_balanced", 0.51)
]

scoring_results = []

for name, threshold in configurations:

    model = models[name]

    probabilities = model.predict_proba(
        scoring.narrative
    )

    predictions = model.classes_[
        probabilities.argmax(axis=1)
    ]

    confidence = probabilities.max(axis=1)

    accepted = confidence >= threshold

    scoring_results.append({
        "model": name,
        "threshold": threshold,
        "total_claims": len(scoring),
        "classified": accepted.sum(),
        "unclassified": (~accepted).sum(),
        "coverage": accepted.mean(),
        "classified_incurred": scoring.loc[
            accepted, "incurred_loss"
        ].sum(),
        "unclassified_incurred": scoring.loc[
            ~accepted, "incurred_loss"
        ].sum()
    })

    if name == "V2_word_character":

        scoring["predicted_category"] = predictions
        scoring["model_score"] = confidence

        scoring["reported_category"] = np.where(
            accepted,
            predictions,
            "unclassified"
        )

        scoring.to_csv(
            "reports/v2_scoring_predictions.csv",
            index=False
        )

print("\nOperational Scoring Comparison")

print(
    pd.DataFrame(scoring_results)
    .round(4)
    .to_string(index=False)
)

# ==========================================
# INDEPENDENT SYNTHETIC CHALLENGE TEST
# ==========================================

challenge = pd.DataFrame([

    ("Unit was stationary at a light when struck from behind.",
     "rear_end"),

    ("Insd failed to brake and hit the car directly in front.",
     "rear_end"),

    ("CMV moved into occupied adjacent lane.",
     "lane_change"),

    ("Driver merged right and clipped passing automobile.",
     "lane_change"),

    ("Insured proceeded through red signal and hit cross traffic.",
     "intersection"),

    ("Collision occurred during an unprotected left turn.",
     "intersection"),

    ("Unit was backing toward warehouse and hit a post.",
     "backing"),

    ("Drv was reversing out of delivery bay when contact occurred.",
     "backing"),

    ("Trailer lost stability on bend and came to rest on its side.",
     "rollover"),

    ("CMV flipped over while navigating highway curve.",
     "rollover"),

    ("Loss reported by dispatch. Circumstances unknown.",
     "ambiguous"),

    ("Vehicle damage reported. Investigation pending.",
     "ambiguous"),

    ("Accident occurred during delivery. No further details.",
     "ambiguous"),

    ("Insured vehicle involved in collision. Report pending.",
     "ambiguous")

], columns=["narrative", "expected"])


# Freeze our selected model and threshold

model = models["V2_word_character"]
threshold = 0.54


# Generate predictions

probabilities = model.predict_proba(
    challenge.narrative
)

challenge["prediction"] = model.classes_[
    probabilities.argmax(axis=1)
]

challenge["model_score"] = probabilities.max(axis=1)

challenge["accepted"] = (
    challenge.model_score >= threshold
)

challenge["reported_category"] = np.where(
    challenge.accepted,
    challenge.prediction,
    "unclassified"
)


# Evaluate outcomes

ambiguous = challenge.expected.eq("ambiguous")
accepted = challenge.accepted
correct = challenge.prediction.eq(challenge.expected)

challenge["outcome"] = np.select(
    [
        ~ambiguous & accepted & correct,
        ~ambiguous & ~accepted,
        ambiguous & ~accepted
    ],
    [
        "correct_classification",
        "unnecessary_abstention",
        "appropriate_abstention"
    ],
    default="incorrect_acceptance"
)


# Display individual results

print("\nCHALLENGE DATASET RESULTS")

print(challenge[[
    "expected",
    "prediction",
    "model_score",
    "reported_category",
    "outcome"
]].round(4).to_string(index=False))


# Calculate performance metrics

print("\nCHALLENGE OUTCOMES")

print(challenge.outcome.value_counts())

print("\nClassification coverage:",
      round(accepted.mean(), 4))

print("Accepted accuracy:",
      round(correct[accepted].mean(), 4)
      if accepted.any() else None)

print("Clear narrative classification rate:",
      round((accepted & correct & ~ambiguous).sum()
            / (~ambiguous).sum(), 4))

print("Ambiguous narrative abstention rate:",
      round((ambiguous & ~accepted).sum()
            / ambiguous.sum(), 4))


# Export results

challenge.to_csv(
    "reports/challenge_results.csv",
    index=False
)
