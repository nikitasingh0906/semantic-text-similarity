
from pathlib import Path
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from nli import classify_relationship


BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "nli_test_sentences.csv"

df = pd.read_csv(DATA_PATH)

predictions = []

for _, row in df.iterrows():

    result = classify_relationship(
        row["sentence1"],
        row["sentence2"]
    )

    predictions.append(result["relationship"])


df["predicted_relationship"] = predictions

# Calculate evaluation metrics
accuracy = accuracy_score(
    df["expected_relationship"],
    df["predicted_relationship"]
)

print("\nNLI Model Evaluation")
print("--------------------")

print("Accuracy:", round(accuracy, 4))

print("\nClassification Report:")

print(
    classification_report(
        df["expected_relationship"],
        df["predicted_relationship"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        df["expected_relationship"],
        df["predicted_relationship"],
        labels=["contradiction", "entailment", "neutral"]
    )
)

# Save predictions
OUTPUT_PATH = BASE_DIR / "data" / "nli_evaluation_results.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\nResults saved to:", OUTPUT_PATH)
