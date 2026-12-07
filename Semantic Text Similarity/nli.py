
from sentence_transformers import CrossEncoder
from scipy.special import softmax

# Load the Natural Language Inference model
MODEL_NAME = "cross-encoder/nli-deberta-v3-base"

model = CrossEncoder(MODEL_NAME)

# Label order specified by the model
LABELS = [
    "contradiction",
    "entailment",
    "neutral"
]


def classify_relationship(sentence1, sentence2):

    # Treat sentence 1 as the premise
    # and sentence 2 as the hypothesis
    logits = model.predict([
        (sentence1, sentence2)
    ])[0]

    # Convert model logits into probabilities
    probabilities = softmax(logits)

    # Find the class with the highest probability
    predicted_index = probabilities.argmax()

    result = {
        "relationship": LABELS[predicted_index],
        "contradiction_score": float(probabilities[0]),
        "entailment_score": float(probabilities[1]),
        "neutral_score": float(probabilities[2])
    }

    return result


if __name__ == "__main__":

    sentence1 = "I love myself."
    sentence2 = "I hate myself."

    result = classify_relationship(sentence1, sentence2)

    print("\nSentence 1:", sentence1)
    print("Sentence 2:", sentence2)

    print("\nPredicted Relationship:",
          result["relationship"])

    print("\nClass Probabilities:")

    for label in LABELS:
        print(
            label.capitalize(),
            ":",
            round(result[f"{label}_score"], 4)
        )
