
import pandas as pd

from similarity import calculate_similarity


# Load test dataset
df = pd.read_csv("data/sentences.csv")


# Calculate similarity for every pair
scores = []

for _, row in df.iterrows():

    score = calculate_similarity(
        row["sentence1"],
        row["sentence2"]
    )

    scores.append(score)


df["similarity_score"] = scores


# Display results
print(df[
    [
        "sentence1",
        "sentence2",
        "expected_relationship",
        "similarity_score"
    ]
])


# Save results
df.to_csv(
    "evaluation_results.csv",
    index=False
)

print("\nEvaluation completed.")
