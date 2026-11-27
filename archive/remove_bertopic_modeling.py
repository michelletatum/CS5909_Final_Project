# from sentence_transformers import SentenceTransformer
# from sklearn.feature_extraction.text import CountVectorizer
# from bertopic import BERTopic
# from bertopic.representation import KeyBERTInspired
# import numpy as np
# from umap import UMAP
# from hdbscan import HDBSCAN
# from sklearn.feature_extraction import text
# from bertopic.representation import TextGeneration
# from transformers import pipeline
# import pandas as pd
# import json 

# custom_stopwords = (
#     list(text.ENGLISH_STOP_WORDS)
#     + [
#         "city",
#         "county",
#         "district",
#         "area",
#         "located",
#         "language",
#         "people",
#         "state",
#         "country",
#         "known"
#     ]
# )
# embedding_model = SentenceTransformer(
#     "all-mpnet-base-v2"
# )

# vectorizer_model = CountVectorizer(
#     stop_words=custom_stopwords + ["english"],
#     ngram_range=(1, 3),
#     min_df=5,
#     max_df=0.60
# )

# umap_model = UMAP(
#     n_neighbors=15,
#     n_components=5,
#     min_dist=0.0,
#     metric="cosine",
#     random_state=42
# )

# #use these settings for 10k articles
# # umap_model = UMAP(
# #     n_neighbors=30,
# #     n_components=5,
# #     min_dist=0.0,
# #     metric="cosine",
# #     low_memory=True, # might remove this
# #     random_state=42
# # )

# hdbscan_model = HDBSCAN(
#     # for 10k articles, use 30 min cluster size and min samples=10
#     min_cluster_size=8,
#     min_samples=2,
#     prediction_data=True
# )

# topic_model = BERTopic(
#     embedding_model=embedding_model,
#     vectorizer_model=vectorizer_model,
#     representation_model=KeyBERTInspired(),
#     umap_model=umap_model,
#     hdbscan_model=hdbscan_model,
#     calculate_probabilities=True,
#     # make topic size 30 or 50 for 10k articles
#     min_topic_size=10,
#     #nr_topics="auto"
# )



# def run_bertopic(df):

#     documents = (
#         df["topic_text"]
#         .fillna("")
#         .astype(str)
#         .tolist()
#     )
#     embeddings = embedding_model.encode(
#         documents,
#         show_progress_bar=True,
#         batch_size=128
#     )

#     topics, probs = topic_model.fit_transform(
#         documents, embeddings
#     )
    
#     for topic_id in topic_model.get_topics():

#         if topic_id == -1:
#             continue

#         keywords = [
#             word
#             for word, _
#             in topic_model.get_topic(topic_id)[:10]
#         ]

#         print(topic_id)
#         print(", ".join(keywords))
    
    
#     topic_info = topic_model.get_topic_info()

#     num_topics = len(topic_info[topic_info.Topic != -1])

#     num_outliers = sum(
#         1 for t in topics if t == -1
#     )

#     outlier_pct = (
#         num_outliers / len(topics)
#     ) * 100

#     print(f"Topics: {num_topics}")
#     print(f"Outliers: {num_outliers}")
#     print(f"Outlier %: {outlier_pct:.2f}")


#     diversity = topic_diversity(topic_model)

#     print(
#         f"Topic Diversity: {diversity:.3f}"
#     )
    
#     sizes = topic_info[
#         topic_info.Topic != -1
#     ]["Count"]

#     print(
#         f"Mean Topic Size: {sizes.mean():.2f}"
#     )

#     print(
#         f"Largest Topic: {sizes.max()}"
#     )

#     print(
#         f"Smallest Topic: {sizes.min()}"
#     )

#     df["bertopic_id"] = topics

   

#     df["bertopic_probability"] = [
#         float(np.max(p))
#         if p is not None
#         else None
#         for p in probs
#     ]

#     topic_info = topic_model.get_topic_info()
#     topic_review = []

#     # for topic_id in topic_info.Topic:

#     #     if topic_id == -1:
#     #         continue

#     #     keywords = [
#     #         word
#     #         for word, _
#     #         in topic_model.get_topic(topic_id)[:15]
#     #     ]

#     #     count = int(
#     #         topic_info.loc[
#     #             topic_info["Topic"] == topic_id,
#     #             "Count"
#     #         ].iloc[0]
#     #     )

#     #     try:
#     #         rep_doc = (
#     #             topic_model
#     #             .get_representative_docs(topic_id)[0]
#     #         )

#     #         rep_doc = rep_doc[:300]

#     #     except Exception:
#     #         rep_doc = ""

#     #     topic_review.append({
#     #         "topic_id": topic_id,
#     #         "document_count": count,
#     #         "keywords": ", ".join(keywords),
#     #         "representative_doc": rep_doc,
#     #         "label": ""
#     #     })

#     # review_df = pd.DataFrame(topic_review)

#     # review_df.to_csv(
#     #     "topic_review.csv",
#     #     index=False
#     # )
#     # labels = {}
#     # topic_labels = []

#     # for topic_id in topic_info.Topic:

#     #     if topic_id == -1:
#     #         continue

#     #     keywords = [
#     #         word
#     #         for word, _
#     #         in topic_model.get_topic(topic_id)[:15]
#     #     ]

#     #     topic_labels.append({
#     #         "topic_id": topic_id,
#     #         "keywords": ", ".join(keywords)
#     #     })

#     # labels_df = pd.DataFrame(topic_labels)

#     # labels_df.to_csv(
#     #     "topic_keywords.csv",
#     #     index=False
#     # )

#     with open("label_map.json", "r", encoding="utf-8") as f:
#         label_map = json.load(f)
    
#     label_map = {
#     int(k): v
#     for k, v in label_map.items()
# }  
    
#     print(f"Label count: {len(label_map)}")

#     print("Max topic key:")
#     print(max(label_map.keys()))

#     print("Topic 17:")
#     print(label_map.get(17))

#     print("Topic 23:")
#     print(label_map.get(23))

#     print("Topic 12:")
#     print(label_map.get(12))

#     print("Mapped sample:")
#     print(
#         df["bertopic_id"]
#         .map(label_map)
#         .head(20)
#     )
    
#     print("Sample BERTopic IDs:")
#     print(df["bertopic_id"].head())

#     print("\nLabel map keys:")
#     print(list(label_map.keys())[:10])

#     print("\nBERTopic ID type:")
#     print(type(df["bertopic_id"].iloc[0]))

#     print("\nLabel map key type:")
#     print(type(next(iter(label_map.keys()))))
    
#     df["bertopic_label"] = (
#     df["bertopic_id"]
#     .map(label_map)
#     .fillna("Other")
# )
#     print(df["bertopic_id"].map(label_map).head(20))
#     print(label_map.get(17))
#     print(label_map.get(23))
#     print(label_map.get(12))

#     metrics = {
#     "num_documents": len(documents),
#     "num_topics": num_topics,
#     "outliers": num_outliers,
#     "outlier_pct": round(outlier_pct, 2),
#     "topic_diversity": round(diversity, 3),
# }

#     print(metrics)
    
#     print(
#     df[
#         ["bertopic_id", "bertopic_label"]
#     ].head(20)
# )


#     return df


# def topic_diversity(model, top_k=10):
#     topics = model.get_topics()

#     words = []

#     for topic_id, topic_words in topics.items():
#         if topic_id == -1:
#             continue

#         words.extend(
#             [w for w, _ in topic_words[:top_k]]
#         )

#     unique_words = len(set(words))
#     total_words = len(words)

#     return unique_words / total_words


#     text = text.split("\n")[0]

#     text = text.replace(
#         "Label:",
#         ""
#     )

#     text = text.replace(
#         "Topic Label:",
#         ""
#     )

#     text = text.strip()

#     words = text.split()[:8]

#     return " ".join(words)


# def export_bertopic_artifacts(
#     df,
#     topic_model,
#     metrics,
#     output_prefix="wikipedia"
# ):

#     topic_info = topic_model.get_topic_info()

#     #
#     # Topic review file
#     #
#     topic_review = []

#     for topic_id in topic_info.Topic:

#         if topic_id == -1:
#             continue

#         keywords = [
#             word
#             for word, _
#             in topic_model.get_topic(topic_id)[:15]
#         ]

#         count = int(
#             topic_info.loc[
#                 topic_info["Topic"] == topic_id,
#                 "Count"
#             ].iloc[0]
#         )

#         topic_review.append({
#             "topic_id": topic_id,
#             "document_count": count,
#             "keywords": ", ".join(keywords),
#             "label": ""
#         })

#     review_df = pd.DataFrame(topic_review)

#     review_df.to_csv(
#         f"{output_prefix}_topic_review.csv",
#         index=False
#     )

#     #
#     # Metrics export
#     #
#     with open(
#         f"{output_prefix}_metrics.json",
#         "w",
#         encoding="utf-8"
#     ) as f:

#         json.dump(
#             metrics,
#             f,
#             indent=2
#         )

#     #
#     # Final article assignments
#     #
#     df.to_csv(
#         f"{output_prefix}_BERT.csv",
#         index=False
#     )

#     print(
#         f"Exported:\n"
#         f"  {output_prefix}_BERT.csv\n"
#         f"  {output_prefix}_topic_review.csv\n"
#         f"  {output_prefix}_metrics.json"
#     )