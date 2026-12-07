
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def compare_multiple_sentences(reference, candidates):

    # Generate reference embedding
    reference_embedding = model.encode([reference])

    # Generate candidate embeddings
    candidate_embeddings = model.encode(candidates)

    # Calculate similarity
    scores = cosine_similarity(
        reference_embedding,
        candidate_embeddings
    )[0]

    # Create result dataframe
    results = pd.DataFrame({
        "Sentence": candidates,
        "Similarity Score": scores
    })

    # Sort by similarity
    results = results.sort_values(
        by="Similarity Score",
        ascending=False
    )

    return results


if __name__ == "__main__":

    reference = (
        "Looking for a Python developer "
        "with machine learning experience."
    )

    candidates = [
        "Python developer experienced in ML and NLP.",
        "Digital marketing professional with SEO experience.",
        "Software engineer with experience in Java."
    ]

    results = compare_multiple_sentences(
        reference,
        candidates
    )

    print(results)
