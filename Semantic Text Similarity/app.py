

import streamlit as st

from similarity import (
    calculate_similarity,
    get_embedding_details
)

from nli import classify_relationship


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Semantic Similarity Analyzer",
    page_icon="🧠",
    layout="centered"
)


# --------------------------------------------------
# 2. APPLICATION HEADING
# --------------------------------------------------

st.title("🧠 Semantic Text Similarity Analyzer")

st.write(
    "Compare two sentences using NLP, "
    "sentence embeddings, cosine similarity "
    "and Natural Language Inference."
)

st.divider()


# --------------------------------------------------
# 3. INPUT SECTION
# --------------------------------------------------

st.subheader("Enter your sentences")

sentence1 = st.text_area(
    "Sentence 1",
    placeholder="Example: I love learning artificial intelligence."
)

sentence2 = st.text_area(
    "Sentence 2",
    placeholder="Example: I enjoy studying machine learning."
)


# --------------------------------------------------
# 4. COMPARE BUTTON
# --------------------------------------------------

if st.button("Compare Sentences", type="primary"):

    # Validate inputs
    if not sentence1.strip() or not sentence2.strip():

        st.warning("Please enter both sentences.")

    else:

        try:

            with st.spinner(
                "Analyzing semantic similarity and sentence relationship..."
            ):

                # ----------------------------------
                # 5. SEMANTIC SIMILARITY
                # ----------------------------------

                score = calculate_similarity(
                    sentence1,
                    sentence2
                )

                # ----------------------------------
                # 6. CONTRADICTION / NLI DETECTION
                # ----------------------------------

                relationship = classify_relationship(
                    sentence1,
                    sentence2
                )

                # ----------------------------------
                # 7. EMBEDDING INFORMATION
                # ----------------------------------

                details1 = get_embedding_details(sentence1)
                details2 = get_embedding_details(sentence2)

            # --------------------------------------
            # 8. SIMILARITY RESULTS
            # --------------------------------------

            st.divider()

            st.subheader("📊 Similarity Results")

            st.metric(
                label="Cosine Similarity",
                value=f"{score:.4f}"
            )

            if score >= 0.75:
                st.success("High semantic similarity")

            elif score >= 0.45:
                st.info("Moderate semantic similarity")

            else:
                st.warning("Low semantic similarity")

            # --------------------------------------
            # 9. SIMILARITY VISUALIZATION
            # --------------------------------------

            st.write("### Similarity Visualization")

            visual_score = (score + 1) / 2

            st.progress(
                min(max(visual_score, 0.0), 1.0)
            )

            st.caption(
                "The progress bar maps cosine similarity "
                "from [-1, 1] to [0, 1]. "
                "It is not a percentage of meaning matched."
            )

            # --------------------------------------
            # 10. NLI RELATIONSHIP RESULTS
            # --------------------------------------

            st.divider()

            st.subheader("🔍 Sentence Relationship Analysis")

            predicted_relationship = relationship["relationship"]

            if predicted_relationship == "contradiction":

                st.error(
                    "⚠️ Contradiction detected: "
                    "The sentences express conflicting information."
                )

            elif predicted_relationship == "entailment":

                st.success(
                    "✅ Entailment detected: "
                    "Sentence 1 supports the meaning of Sentence 2."
                )

            else:

                st.info(
                    "ℹ️ Neutral relationship: "
                    "Neither sentence clearly supports or contradicts the other."
                )

            # --------------------------------------
            # 11. NLI CLASS PROBABILITIES
            # --------------------------------------

            st.write("### NLI Class Probabilities")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Contradiction",
                    f'{relationship["contradiction_score"]:.2%}'
                )

            with col2:

                st.metric(
                    "Entailment",
                    f'{relationship["entailment_score"]:.2%}'
                )

            with col3:

                st.metric(
                    "Neutral",
                    f'{relationship["neutral_score"]:.2%}'
                )

            # --------------------------------------
            # 12. SENTENCE COMPARISON
            # --------------------------------------

            st.divider()

            st.subheader("📝 Sentence Comparison")

            st.write("**Sentence 1:**", sentence1)

            st.write("**Sentence 2:**", sentence2)

            # --------------------------------------
            # 13. EMBEDDING INFORMATION
            # --------------------------------------

            st.divider()

            st.subheader("🧮 Embedding Information")

            col1, col2 = st.columns(2)

            with col1:

                st.write("**Sentence 1**")

                st.write(
                    "Dimensions:",
                    details1["dimensions"]
                )

            with col2:

                st.write("**Sentence 2**")

                st.write(
                    "Dimensions:",
                    details2["dimensions"]
                )

            # --------------------------------------
            # 14. VIEW EMBEDDING VECTORS
            # --------------------------------------

            with st.expander("View Embedding Vectors"):

                st.write("**Sentence 1 Embedding:**")

                st.write(details1["vector"])

                st.write("**Sentence 2 Embedding:**")

                st.write(details2["vector"])

        except Exception as e:

            st.error(
                "An error occurred during analysis. "
                "Please check your model installation and terminal."
            )

            st.exception(e)
