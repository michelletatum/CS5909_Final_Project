from bertopic import BERTopic
from sentence_transformers import (
    SentenceTransformer
)

from sklearn.feature_extraction.text import CountVectorizer

VECTORIZER_MODEL = CountVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    #min_df=2
)


# TODO - improve topic labels

def run_bertopic(df):

    df["topic_text"] = (
        df["article_text"]
        .fillna("")
        .apply(
            lambda x:
            " ".join(
                x.split()[:250]
            )
        )
    )

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    topic_model = BERTopic(
        vectorizer_model=VECTORIZER_MODEL,
        min_topic_size=20,
        calculate_probabilities=True,
        #verbose=True
    )

    documents = (
        df["topic_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    topics, probs = topic_model.fit_transform(
        documents
    )

    df["bertopic_id"] = topics

    df["bertopic_probability"] = [
        float(max(p))
        if p is not None
        else None
        for p in probs
    ]

    topic_info = topic_model.get_topic_info()

    labels = {}

    for topic in topic_info.Topic:

        if topic == -1:
            continue

        words = topic_model.get_topic(topic)

        labels[topic] = ", ".join(
            [w[0] for w in words[:3]]
        )

    df["bertopic_label"] = (
        df["bertopic_id"]
        .map(labels)
    )

    return df