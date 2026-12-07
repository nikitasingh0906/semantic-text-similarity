
from nli import classify_relationship


def test_nli_output_labels():

    result = classify_relationship(
        "I love myself.",
        "I hate myself."
    )

    assert result["relationship"] in [
        "contradiction",
        "entailment",
        "neutral"
    ]


def test_probabilities_sum_to_one():

    result = classify_relationship(
        "A man is eating pizza.",
        "A man is eating food."
    )

    total = (
        result["contradiction_score"]
        + result["entailment_score"]
        + result["neutral_score"]
    )

    assert abs(total - 1.0) < 0.001
