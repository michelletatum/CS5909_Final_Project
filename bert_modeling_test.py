import json
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sklearn.feature_extraction import text
from umap import UMAP
from hdbscan import HDBSCAN


# =====================================================
# MODEL CONFIGURATION
# =====================================================
custom_stopwords = (
    list(text.ENGLISH_STOP_WORDS)
    + [
        "city",
        "county",
        "district",
        "area",
        "located",
        "language",
        "people",
        "state",
        "country",
        "known"
    ]
)
embedding_model = SentenceTransformer(
    "all-mpnet-base-v2"
)

vectorizer_model = CountVectorizer(
    stop_words=custom_stopwords + ["english"],
    ngram_range=(1, 3),
    min_df=5,
    max_df=0.60
)


umap_model = UMAP(
    n_neighbors=50,
    n_components=10,
    min_dist=0.0,
    metric="cosine",
    low_memory=True, # might remove this
    random_state=42
)

# for 10k articles, use 30 min cluster size and min samples=10
hdbscan_model = HDBSCAN(
    min_cluster_size=30,
    min_samples=5,
    prediction_data=True
)
# hdbscan_model = HDBSCAN(
#     min_cluster_size=30,
#     min_samples=10,
#     prediction_data=True
# )

topic_model = BERTopic(
    embedding_model=embedding_model,
    vectorizer_model=vectorizer_model,
    representation_model=KeyBERTInspired(),
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    # make topic size 30 or 50 for 10k articles
    min_topic_size=50,
    calculate_probabilities=True,
    verbose=True
)


# =====================================================
# METRICS
# =====================================================

def topic_diversity(model, top_k=10):

    topics = model.get_topics()

    words = []

    for topic_id, topic_words in topics.items():

        if topic_id == -1:
            continue

        words.extend(
            [w for w, _ in topic_words[:top_k]]
        )

    return len(set(words)) / len(words)


# =====================================================
# TOPIC REVIEW EXPORT
# =====================================================

def export_topic_review(
    topic_model,
    topic_info,
    output_file="topic_review.csv"
):

    topic_review = []

    for topic_id in topic_info.Topic:

        if topic_id == -1:
            continue

        keywords = [
            word
            for word, _
            in topic_model.get_topic(topic_id)[:15]
        ]

        count = int(
            topic_info.loc[
                topic_info["Topic"] == topic_id,
                "Count"
            ].iloc[0]
        )

        try:

            representative_doc = (
                topic_model
                .get_representative_docs(topic_id)[0]
            )

            representative_doc = (
                representative_doc[:500]
            )

        except Exception:

            representative_doc = ""

        topic_review.append({
            "topic_id": topic_id,
            "document_count": count,
            "keywords": ", ".join(keywords),
            "representative_doc": representative_doc,
            "label": ""
        })

    review_df = pd.DataFrame(
        topic_review
    )

    review_df.to_csv(
        output_file,
        index=False
    )

    print(
        f"Created {output_file}"
    )


# =====================================================
# LOAD LABELS
# =====================================================

def load_labels(
    review_file="topic_review.csv"
):

    try:

        review_df = pd.read_csv(
            review_file
        )

        review_df = review_df[
            review_df["label"]
            .notna()
        ]

        review_df = review_df[
            review_df["label"]
            .astype(str)
            .str.strip()
            != ""
        ]

        label_map = dict(
            zip(
                review_df["topic_id"],
                review_df["label"]
            )
        )

        return label_map

    except Exception as e:

        print(
            f"Unable to load labels: {e}"
        )

        return {}


# =====================================================
# MAIN BERTopic FUNCTION
# =====================================================

def run_bertopic(df):

    documents = (
        df["topic_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    print(
        f"Documents for BERTopic: {len(documents)}"
    )

    embeddings = (
        embedding_model.encode(
            documents,
            batch_size=128,
            show_progress_bar=True
        )
    )

    topics, probs = (
        topic_model.fit_transform(
            documents,
            embeddings
        )
    )

    topic_info = (
        topic_model.get_topic_info()
    )

    # ---------------------------------
    # Metrics
    # ---------------------------------

    num_topics = len(
        topic_info[
            topic_info.Topic != -1
        ]
    )

    num_outliers = sum(
        1
        for t in topics
        if t == -1
    )

    outlier_pct = (
        num_outliers /
        len(topics)
    ) * 100

    diversity = (
        topic_diversity(
            topic_model
        )
    )

    sizes = (
        topic_info[
            topic_info.Topic != -1
        ]["Count"]
    )

    print(
        f"Topics: {num_topics}"
    )

    print(
        f"Outliers: {num_outliers}"
    )

    print(
        f"Outlier %: "
        f"{outlier_pct:.2f}"
    )

    print(
        f"Topic Diversity: "
        f"{diversity:.3f}"
    )

    print(
        f"Mean Topic Size: "
        f"{sizes.mean():.2f}"
    )

    print(
        f"Largest Topic: "
        f"{sizes.max()}"
    )

    print(
        f"Smallest Topic: "
        f"{sizes.min()}"
    )

    # ---------------------------------
    # Topic Review Export
    # ---------------------------------

    import os

    if not os.path.exists(
        "topic_review.csv"
    ):
        export_topic_review(
            topic_model,
            topic_info,
            "topic_review.csv"
        )


    # ---------------------------------
    # Add IDs / Probabilities
    # ---------------------------------

    df["bertopic_id"] = topics

    df["bertopic_probability"] = [

        float(np.max(p))
        if p is not None
        else None

        for p in probs
    ]

    # ---------------------------------
    # Labels
    # ---------------------------------

    label_map = load_labels(
        "topic_review.csv"
    )
    print(
    f"Loaded labels: {len(label_map)}"
    )

    print(
        list(label_map.items())[:5]
    )

    df["bertopic_label"] = (
        df["bertopic_id"]
        .map(label_map)
        .fillna("Other")
    )

    # ---------------------------------
    # Metrics Export
    # ---------------------------------

    metrics = {

        "num_documents":
            len(documents),

        "num_topics":
            num_topics,

        "outliers":
            num_outliers,

        "outlier_pct":
            round(
                outlier_pct,
                2
            ),

        "topic_diversity":
            round(
                diversity,
                3
            )
    }

    with open(
        "bertopic_metrics.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2
        )

    print(metrics)

    return df


