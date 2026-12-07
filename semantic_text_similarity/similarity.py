
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# Load the model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


def generate_embedding(sentence):
    """
    Convert a sentence into a numerical vector.
    """

    embedding = model.encode([sentence])

    return embedding


def calculate_similarity(sentence1, sentence2):
    """
    Calculate cosine similarity between two sentences.
    """

    # Generate embeddings
    embedding1 = generate_embedding(sentence1)
    embedding2 = generate_embedding(sentence2)

    # Calculate similarity
    score = cosine_similarity(
        embedding1,
        embedding2
    )[0][0]

    return float(score)


if __name__ == "__main__":

    sentence1 = "I love machine learning."

    sentence2 = "I enjoy studying artificial intelligence."

    score = calculate_similarity(
        sentence1,
        sentence2
    )

    print("Sentence 1:", sentence1)
    print("Sentence 2:", sentence2)

    print("Similarity Score:", round(score, 4))
def get_embedding_details(sentence):

    embedding = generate_embedding(sentence)

    return {
        "dimensions": embedding.shape[1],
        "vector": embedding[0].tolist()
    }