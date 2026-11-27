import json
import numpy as np
import pandas as pd
import os
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sklearn.feature_extraction import text
from umap import UMAP
from hdbscan import HDBSCAN

# MODEL CONFIGURATION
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
        "known"])

embedding_model = SentenceTransformer("all-mpnet-base-v2")
vectorizer_model = CountVectorizer(
    stop_words=custom_stopwords + ["english"],
    ngram_range=(1, 3),
    min_df=5,
    max_df=0.60)

umap_model = UMAP(
    n_neighbors=50,
    n_components=10,
    min_dist=0.0,
    metric="cosine",
    low_memory=True, 
    random_state=42)

hdbscan_model = HDBSCAN(
    min_cluster_size=30,
    min_samples=5,
    prediction_data=True)

topic_model = BERTopic(
    embedding_model=embedding_model,
    vectorizer_model=vectorizer_model,
    representation_model=KeyBERTInspired(),
    umap_model=umap_model,
    hdbscan_model=hdbscan_model,
    min_topic_size=50,
    calculate_probabilities=True,
    verbose=True)

def topic_diversity(model, top_k=10):
    """returns diversity of top 10 (default) topics in model

    Args:
        model (_type_): BERTopic model
        top_k (int): Defaults to 10.

    Returns:
        int: len set words / total set
    """
    topics = model.get_topics()
    words = []
    for topic_id, topic_words in topics.items():
        if topic_id == -1:
            continue
        words.extend(
            [w for w, _ in topic_words[:top_k]]
        )

    return len(set(words)) / len(words)


def export_topic_review(
    topic_model,
    topic_info,
    output_file="topic_review.csv"):
    """outputs topic keywords, skips if topic -1

    Args:
        topic_model (_type_): BERTopic model
        topic_info (_type_): _description_
        output_file (df): Defaults to "topic_review.csv".
    """

    topic_review = []

    for topic_id in topic_info.Topic:

        if topic_id == -1:
            continue

        keywords = [
            word
            for word, _
            in topic_model.get_topic(topic_id)[:15]]

        count = int(
            topic_info.loc[
                topic_info["Topic"] == topic_id,
                "Count"
            ].iloc[0])

        try:
            representative_doc = (
                topic_model
                .get_representative_docs(topic_id)[0])

            representative_doc = (
                representative_doc[:500])

        except Exception:

            representative_doc = ""

        topic_review.append({
            "topic_id": topic_id,
            "document_count": count,
            "keywords": ", ".join(keywords),
            "representative_doc": representative_doc,
            "label": ""})

    review_df = pd.DataFrame(
        topic_review)

    review_df.to_csv(
        output_file,
        index=False)


def load_labels(review_file="topic_review.csv"):
    """
    Load labels if already exist.
    if no labels, returns empty dict.

    Args:
        review_file (str, optional): Defaults to "topic_review.csv".

    Returns:
        dict: label map if exists
    """

    try:
        review_df = pd.read_csv(review_file)
        review_df = review_df[
            review_df["label"]
            .notna()]

        review_df = review_df[
            review_df["label"]
            .astype(str)
            .str.strip()
            != ""]

        label_map = dict(
            zip(
                review_df["topic_id"],
                review_df["label"]))

        return label_map

    except Exception as e:
        print(f"Unable to load labels: {e}")
        return {}

def run_bertopic(df):
    """runs and exports BERTopic data

    Args:
        df (dataframe): dataframe with topic text

    Returns:
        dataframe: dataframe with topic assigned
    """

    documents = (
        df["topic_text"]
        .fillna("")
        .astype(str)
        .tolist())

    embeddings = (
        embedding_model.encode(
            documents,
            batch_size=128,
            show_progress_bar=True))

    topics, probs = (
        topic_model.fit_transform(
            documents,
            embeddings))

    topic_info = (topic_model.get_topic_info())

    # Metrics

    num_topics = len(
        topic_info[
            topic_info.Topic != -1])

    num_outliers = sum(
        1
        for t in topics
        if t == -1)

    outlier_pct = (
        num_outliers /
        len(topics)) * 100

    diversity = (
        topic_diversity(
            topic_model))

    # export
    if not os.path.exists(
        "topic_review.csv"
    ):
        export_topic_review(
            topic_model,
            topic_info,
            "topic_review.csv"
        )


    df["bertopic_id"] = topics

    df["bertopic_probability"] = [

        float(np.max(p))
        if p is not None
        else None

        for p in probs
    ]

    # label map 
    label_map = load_labels("topic_review.csv")

    df["bertopic_label"] = (
        df["bertopic_id"]
        .map(label_map)
        .fillna("Other"))

    
    # export
    metrics = {
        "num_documents":
            len(documents),

        "num_topics":
            num_topics,

        "outliers":
            num_outliers,

        "outlier_pct":
            round(outlier_pct,2),

        "topic_diversity":
            round(diversity,3)}

    with open(
        "bertopic_metrics.json",
        "w",
        encoding="utf-8") as f:

        json.dump(
            metrics,
            f,
            indent=2)
        
    # save embeddings
    np.save("wiki_embeddings.npy",embeddings)

    print(metrics)
    return df


