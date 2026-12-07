
from similarity import (
    generate_embedding,
    calculate_similarity
)


def test_embedding_dimensions():

    embedding = generate_embedding(
        "Artificial intelligence is interesting."
    )

    assert embedding.shape == (1, 384)


def test_similarity_range():

    score = calculate_similarity(
        "I love machine learning.",
        "I enjoy studying machine learning."
    )

    assert -1 <= score <= 1


def test_identical_sentences():

    score = calculate_similarity(
        "I love Python.",
        "I love Python."
    )

    assert score > 0.99
