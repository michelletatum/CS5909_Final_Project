# %%
# imports and file read
# pip install pandas numpy matplotlib seaborn scikit-learn umap-learn plotly adjusttext
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import umap.umap_ as umap
import plotly.express as px
from scipy.stats import zscore
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction import text
from adjustText import adjust_text
import textstat
from collections import Counter
import re

# LOAD DATA
raw_df = pd.read_csv("data/processed/wikipedia_final_dataset.csv",encoding="utf-8")
df = raw_df


# %%
# check dataframe
print(df.shape)
print(df.columns)
# pre-filtering stats

# Average Flesch Reading Ease Score
avg_flesch = df["flesch_score"].mean()
print(f"Average Flesch Score: {avg_flesch:.2f}")

# Average SMOG Score
avg_smog = df["smog_score"].mean()
print(f"Average SMOG Score: {avg_smog:.2f}")

# Average Lexical Diversity
avg_lexical = df["lexical_diversity"].mean()
print(f"Average Lexical Diversity: {avg_lexical:.3f}")

# Average Article Length
avg_length = df["word_count"].mean()
print(f"Average Article Length: {avg_length:.2f}")

# %%
# clean data, create outliers dataframe, create new columns
# ------------------------------------------------------------
# BASIC CLEANING
# ------------------------------------------------------------

# Remove exact duplicate rows
df = df.drop_duplicates(subset="article_id")
total_rows_pre = df.shape[0]
print(f"Total rows -dups: {total_rows_pre}")

# rows removed by at least one filter
outliers_df = df[
    (df["flesch_score"] < -100) |
    (df["flesch_score"] > 121) |
    (df["smog_score"] <= 0) |
    (df["smog_score"] >= 150) |
    (df["lexical_diversity"] <= 0) |
    (df["lexical_diversity"] > 1)
].copy()


total_rows_total = df.shape[0]
print(f"Total rows: {total_rows_total}")


# remove invalid outliers
df = df[(df["flesch_score"] >= -100) & (df["flesch_score"] <= 121)].copy() # negative outliers are valid but huge num neg values skews data
df = df[(df["smog_score"] > 0) &(df["smog_score"] < 150)].copy() # less than 30 sentences is not valid, but did not account for this
df = df[(df["lexical_diversity"] > 0) &(df["lexical_diversity"] <= 1)].copy() # should be between 0 and 1

# how many articles were removed?
# 
total_rows_post = df.shape[0]
print(f"Total rows trimmed: {total_rows_post}")

# flech grade level calculated from FRE
df["fre_grade"] = (206.835 - df["flesch_score"]) / 12.85

# normalize views by article age
df['adjusted_views'] = (df['total_views_2015_2025'] /np.sqrt(df['article_age_days']))

# logarithmic views for later processing
df["log_views"] = np.log1p(df["total_views_2015_2025"])

# composite score
# df["overall_score"] = (
#     0.5 * zscore(df["flesch_score"]) +
#     0.35 * (-zscore(df["smog_score"])) +
#     0.15 * -zscore(df["lexical_diversity"])
# )

# %%
# reload embeddings
umap_df = pd.read_parquet(
    "wikipedia_final_dataset_umap.parquet"
)
umap_df["log_views"] = np.log10(umap_df["total_views_2015_2025"] + 1)

# flech grade level calculated from FRE
umap_df["fre_grade"] = (206.835 - umap_df["flesch_score"]) / 12.85
# normalize views by article age
umap_df['adjusted_views'] = (umap_df['total_views_2015_2025'] /np.sqrt(umap_df['article_age_days']))
# logarithmic views for later processing
umap_df["log_views"] = np.log1p(umap_df["total_views_2015_2025"])
umap_df["overall_score"] = (
    0.5 * zscore(umap_df["flesch_score"]) +
    0.35 * (-zscore(umap_df["smog_score"])) +
    0.15 * -zscore(umap_df["lexical_diversity"])
)

embeddings = np.load(
    "wiki_embeddings.npy"
)

# %%
# Establish reference statistics
readability_metrics = [
    "flesch_score",
    "smog_score",
    "lexical_diversity"
]

reference_means = df[readability_metrics].mean()
reference_stds = df[readability_metrics].std(ddof=0)


def calculate_readability_score(data):
    flesch_z = (
        data["flesch_score"] - reference_means["flesch_score"]
    ) / reference_stds["flesch_score"]

    smog_z = (
        data["smog_score"] - reference_means["smog_score"]
    ) / reference_stds["smog_score"]

    lexical_z = (
        data["lexical_diversity"] - reference_means["lexical_diversity"]
    ) / reference_stds["lexical_diversity"]

    return (
        0.5 * flesch_z -
        0.35 * smog_z -
        0.15 * lexical_z
    )


df["overall_score"] = calculate_readability_score(df)

umap_df["overall_score"] = calculate_readability_score(umap_df)

# %%
# basic statistcs
# Average Flesch Reading Ease Score
avg_flesch = df["flesch_score"].mean()
print(f"Average Flesch Score: {avg_flesch:.2f}")

# Average SMOG Score
avg_smog = df["smog_score"].mean()
print(f"Average SMOG Score: {avg_smog:.2f}")

# Average Lexical Diversity
avg_lexical = df["lexical_diversity"].mean()
print(f"Average Lexical Diversity: {avg_lexical:.3f}")

# Average Article Length
avg_length = df["word_count"].mean()
print(f"Average Article Length: {avg_length:.2f} words")

df[["flesch_score", "smog_score", "lexical_diversity", "word_count"]].describe()


# %%
# even more summary
correlation_columns = [
    "adjusted_views",
    "fre_grade",
    "smog_score",
    "lexical_diversity",
    "total_entities",
    
]

# Calculate Spearman correlation matrix
correlations = df[correlation_columns].corr(method="spearman")

# Correlations with adjusted views
print("\nCorrelations with adjusted_views:")


adjusted_view_correlations = (
    correlations["adjusted_views"]
    .drop("adjusted_views")
    .sort_values(ascending=False)
)

print(adjusted_view_correlations.round(2))

# %%
# flesch readability categories
# flesch_bins = [0, 30, 50, 60, 70, 80, 90, 100]

flesch_bins = [
    -np.inf, 30, 50, 60, 70, 80, 90, np.inf
]

flesch_labels = [
    "Very difficult",
    "Difficult",
    "Fairly difficult",
    "Standard",
    "Fairly easy",
    "Easy",
    "Very easy"
]

df["flesch_category"] = pd.cut(
    df["flesch_score"],
    bins=flesch_bins,
    labels=flesch_labels,
    include_lowest=True
)

readability_distribution = (
    df["flesch_category"]
    .value_counts(sort=False)
    .to_frame("article_count")
)

readability_distribution["percent"] = (
    readability_distribution["article_count"] /
    len(df) * 100
)

print(readability_distribution.round(2))

# SMOG readability categories 
smog_bins = [0, 7, 9, 12, 15, 18, np.inf]

smog_labels = [
    "Very easy",
    "Easy",
    "Standard",
    "Fairly difficult",
    "Difficult",
    "Very difficult"
]

df["smog_category"] = pd.cut(
    df["smog_score"],
    bins=smog_bins,
    labels=smog_labels,
    include_lowest=True
)

# Set display order from hardest to easiest
display_order = [
    "Very difficult",
    "Difficult",
    "Fairly difficult",
    "Standard",
    "Easy",
    "Very easy"
]

smog_distribution = (
    df["smog_category"]
    .value_counts()
    .reindex(display_order)
    .to_frame("article_count")
)

smog_distribution["percent"] = (
    smog_distribution["article_count"] / len(df) * 100
)

print(smog_distribution.round(2))



# %%
# compare SMOG and Flesch-Kincaid score(converted)

corr = df["fre_grade"].corr(df["smog_score"])

plt.figure(figsize=(8, 6))
plt.scatter(
    df["fre_grade"],
    df["smog_score"],
    s=18,          # smaller markers
    alpha=0.45,    # transparency reveals density
    color="royalblue",
    edgecolors="indigo",
    linewidths=0.3
)

x_min = df["fre_grade"].min()
x_max = df["fre_grade"].max()

plt.plot(
    [x_min, x_max],
    [x_min, x_max],
    "r--",
    linewidth=2,
    label="y = x"
)

plt.xlim(x_min - 0.1, x_max + 0.1)
plt.ylim(df["smog_score"].min() - 0.5,
         df["smog_score"].max() + 0.5)

plt.xlabel("Approximate Grade from FRE")
plt.ylabel("SMOG Grade")
plt.title(f"SMOG vs Flesch-Based Grade (r = {corr:.2f})")

plt.grid(True, linestyle=":", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.show()


# red line is 1:1 agreement
# SMOG has consistently higher estimates of readability
# flesch - sentence length, average syllables
# SMOG - num polysyballic words

# %%
df[[
    "fre_grade",
    "smog_score",
    "lexical_diversity",
    "overall_score"
]].corr()

# %%
df["score_A"] = (
    0.4 * zscore(df["fre_grade"]) -
    0.3 * zscore(df["smog_score"]) -
    0.3 * zscore(df["lexical_diversity"])
)

df["score_B"] = (
    0.5 * zscore(df["fre_grade"]) -
    0.35 * zscore(df["smog_score"]) -
    0.15 * zscore(df["lexical_diversity"])
)

df["score_C"] = (
    0.6 * zscore(df["fre_grade"]) -
    0.4 * zscore(df["smog_score"])
)
from scipy.stats import spearmanr

print("A vs B:", spearmanr(df["score_A"], df["score_B"]))
print("A vs C:", spearmanr(df["score_A"], df["score_C"]))
print("B vs C:", spearmanr(df["score_B"], df["score_C"]))

# %%
# bests and worsts, plus visualization with 3 data metrics (no entities)

top_5_best = (df.sort_values("overall_score", ascending=False).head(5))
top_5_worst = (df.sort_values("overall_score", ascending=True).head(5))

print("TOP 5 BEST ARTICLES")
print(
    top_5_best[
        ["title", "fre_grade", "smog_score",
         "lexical_diversity", "overall_score"]
    ].to_string(index=False)
)

print("\nTOP 5 WORST ARTICLES")
print(
    top_5_worst[
        ["title", "fre_grade", "smog_score",
         "lexical_diversity", "overall_score"]
    ].to_string(index=False)
)

plt.figure(figsize=(16, 8))

plt.scatter(
    df["smog_score"],
    df["fre_grade"],
    c=df["lexical_diversity"],
    cmap="plasma",
    alpha=0.6,
    s=10
)

plt.colorbar(label="Lexical Diversity")

plt.scatter(
    top_5_best["smog_score"],
    top_5_best["fre_grade"],
    color="green",
    s=50,
    label="Top 5 Best"
)

plt.scatter(
    top_5_worst["smog_score"],
    top_5_worst["fre_grade"],
    color="red",
    s=50,
    label="Top 5 Worst"
)

plt.axvline(
    df["smog_score"].median(),
    color="black",
    linestyle="--",
    alpha=0.5
)

plt.axhline(
    df["fre_grade"].median(),
    color="black",
    linestyle="--",
    alpha=0.5
)

texts = []

# Label extremes
for _, row in top_5_best.iterrows():
   texts.append(
        plt.text(
            row["smog_score"],
            row["fre_grade"],
            row["title"],
            fontsize=8,
            color="darkgreen",
            bbox=dict(
                boxstyle="round,pad=0.2",
                fc="white",
                alpha=0.8,
                ec="none"
            )
        )
    )


for _, row in top_5_worst.iterrows():
    texts.append(
        plt.text(
            row["smog_score"],
            row["fre_grade"],
            row["title"],
            fontsize=8,
            color="darkred",
            bbox=dict(
                boxstyle="round,pad=0.2",
                fc="white",
                alpha=0.8,
                ec="none"
            )
        )
    )
    
adjust_text(
    texts,
    arrowprops=dict(
        arrowstyle="-",
        color="gray",
        lw=0.5
    )
) 
    
plt.xlabel("SMOG Score")
plt.ylabel("Flesch Grade (Adjusted)")
plt.title("Wikipedia Article Readability Landscape")
plt.show()

# %%
# correlation between the four metrics
# df["age_adjusted_popularity"] = (
#     np.log1p(df["total_views_2015_2025"])
#     / np.sqrt(df["article_age_days"]** 0.25)
# )

# Correlations
corr = df[
    [
        "adjusted_views",
        #"log_views",
        "fre_grade",
        "smog_score",
        "lexical_diversity",
        "total_entities",
    ]
].corr()["adjusted_views"].sort_values(ascending=False)

#interpret the correlations
print("\n=== Interpretation ===")
for variable, value in corr.items():
    if variable == "adjusted_views":
        continue

    strength = (
        "strong" if abs(value) >= 0.5
        else "moderate" if abs(value) >= 0.3
        else "weak"
    )

    direction = "positive" if value > 0 else "negative"

    print(
        f"{variable}: {value:.3f} "
        f"({strength} {direction} relationship with adjusted_views)"
    )
    
# Lexical diversity is by far the strongest predictor
# Higher lexical diversity is associated with substantially lower readership.
# Readability grade levels (Flesch and SMOG) are essentially unrelated to readership.
# Entity count has a small positive relationship.
# readability does not seem to be driving readership
# Articles using a more varied vocabulary tend to receive fewer views.

features = [
    "flesch_score",
    "smog_score",
    "lexical_diversity",
    "total_entities"
]

correlations = (
    df[features + ["log_views"]]
    .corr(method="spearman")["log_views"]
    .drop("log_views")
)

# bar chart for article characteristics
# corrs = pd.Series({
#     "Flesch Reading Ease": 0.015,
#     "SMOG Score": 0.035,
#     "Named Entities": 0.113,
#     "Lexical Diversity": -0.208
# })


corrs_sorted = correlations.sort_values()

colors = [
    "#2E86C1" if x > 0 else "#D35454"
    for x in corrs_sorted
]

plt.figure(figsize=(9, 5))

ax = corrs_sorted.plot(
    kind="barh",
    color=colors,
    edgecolor="black",
    linewidth=0.8
)

plt.axvline(0, color="black", linewidth=1.2)

plt.xlabel("Correlation with Adjusted Views")
plt.title("Relationship Between Text Features and Article Readership")

for i, v in enumerate(corrs_sorted):
    # Position text inside the bar
    x = v / 2

    plt.text(
        x,
        i,
        f"{v:.3f}",
        va="center",
        ha="center",
        color="white",
        fontsize=9,
        fontweight="bold"
    )

plt.xlim(-0.47, 0.13)
plt.grid(axis="x", linestyle=":", alpha=0.4)

plt.tight_layout()
plt.show()


# %%
# scatterplot with flesch score (unconverted), smog, lexical diversity 

fig, axes = plt.subplots(2, 2, figsize=(15,5))
axes=axes.flatten()

metrics = [
    "flesch_score",
    "smog_score",
    "lexical_diversity",
    "total_entities"
]




for ax, metric in zip(axes, metrics):

    sns.scatterplot(
        data=df,
        x=metric,
        y="log_views",
        alpha=.3,
        ax=ax
    )

    sns.regplot(
        data=df,
        x=metric,
        y="log_views",
        scatter=False,
        color="red",
        ax=ax
    )
    ax.set_title(metric.replace("_", " ").title())
    # ax.legend()
    ax.text(
        0.05, 0.92,
        f"r = {correlations[metric]:.3f}",
        transform=ax.transAxes,
        color="red",
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
    )

plt.tight_layout()
plt.show()


# %%
# What Kinds of Entities Attract Readers?
# TODO go deeper into entities using the actual named columns - subset maybe for most readable articles?
entity_cols = [
    "num_persons",
    "num_organizations",
    "num_locations",
    "num_events"
]

entity_corr = (
    df[entity_cols + ["adjusted_views"]]
    .corr()["adjusted_views"]
    .drop("adjusted_views")
)

entity_corr.sort_values().plot.barh()

plt.xlabel("Correlation with Adjusted Views")
plt.title("Entity Types Associated with Readership")
plt.show()

# %%
for col in entity_cols:
    print(
        col,
        df[[col, "overall_score"]].corr().iloc[0,1]
    )

# %%
# stats by topic

topic_summary = (
    df.groupby("bertopic_label")
      .agg(
          article_count=("article_id", "count"),
          median_word_count=("word_count", "median"),
          median_views=("adjusted_views", "median"),
          average_flesch=("flesch_score", "mean"),
          average_smog=("smog_score", "mean"),
          average_lexical_diversity=("lexical_diversity", "mean")
      )
      .sort_values("article_count", ascending=False)
)

# print(topic_summary.round(2))

# Create topic-level summary table
topic_summary = (
    df.groupby("bertopic_label")
      .agg(
          article_count=("article_id", "count"),
          median_word_count=("word_count", "median"),
          median_views=("adjusted_views", "median"),
          average_flesch=("flesch_score", "mean"),
          average_smog=("smog_score", "mean"),
          average_lexical_diversity=("lexical_diversity", "mean")
      )
      .sort_values("article_count", ascending=False)
      .reset_index()
)

# Rename columns to reader-friendly labels
topic_summary = topic_summary.rename(
    columns={
        "bertopic_label": "Topic",
        "article_count": "Article Count",
        "median_word_count": "Median Word Count",
        "median_views": "Median Views",
        "average_flesch": "Average Flesch Reading Score",
        "average_smog": "Average SMOG Score",
        "average_lexical_diversity": "Average Lexical Diversity"
    }
)

# Round numeric values for reporting
topic_summary = topic_summary.round({
    "Median Word Count": 0,
    "Median Views": 0,
    "Average Flesch Reading Score": 2,
    "Average SMOG Score": 2,
    "Average Lexical Diversity": 3
})

# Export to CSV
output_file = "topic_summary.csv"
topic_summary.to_csv(output_file, index=False)

print(f"CSV saved to: {output_file}")


# %%
# ok - readability metrics don't seem to have a big effect on readership. Let's look at topic
# Are Some Topics Inherently More Popular?
topic_views = (
    df.groupby("bertopic_label")
      ["adjusted_views"]
      .median()
      .sort_values(ascending=False)
      .head(20)
)
# Number of articles per topic
topic_counts = (
    df.groupby("bertopic_label")
      .size()
      .rename("n_articles")
)

topic_stats = pd.concat([topic_views, topic_counts], axis=1)


# Top 20 topics by median pageviews
top_topics = (
    topic_stats.sort_values("adjusted_views", ascending=False)
               .head(20)
               .sort_values("adjusted_views")
)

# Create labels with article counts
labels = [
    f"{topic} (n={n})"
    for topic, n in zip(top_topics.index, top_topics["n_articles"])
]

plt.figure(figsize=(12, 8))
plt.barh(
    labels,
    top_topics["adjusted_views"]
)

ax = top_topics["adjusted_views"].plot.barh(figsize=(12, 8))

for i, (_, row) in enumerate(top_topics.iterrows()):
    ax.text(
        row["adjusted_views"],
        i,
        f"  n={int(row['n_articles'])}",
        va="center"
    )


plt.xlabel("Median Age-Adjusted Pageviews")
plt.title("20 Most Popular Topics by Median Age-Adjusted Readership")
plt.tight_layout()
plt.show()

# %%
# of the top 5 topics, how does their readability statistics compare to the average article?

# Top 20 topics from the readership chart
top20_topics = [
    "Comic Books",
    "Indian History & Society",
    "Indian Cinema",
    "Military Aviation",
    "Chemistry",
    "Hinduism & Buddhism",
    "Gender & Society",
    "Crime",
    "Film & Theater",
    "Automotive Engineering",
    "NFL Team Seasons",
    "Video Games",
    "Combat Sports",
    "Scuba Diving",
    "Television Series",
    "Professional Wrestling",
    "Reality Television",
    "Military Vehicles",
    "Anime & Manga",
    "Renewable Energy",
    "Uncategorized"
]

# Readability metrics
metrics = [
    "flesch_score",
    "fre_grade",
    "smog_score",
    "lexical_diversity"
]

# Overall corpus averages
corpus_avg = df[metrics].mean()

# Topic-level statistics
summary = (
    df[df["bertopic_label"].isin(top20_topics)]
    .groupby("bertopic_label")
    .agg(
        n_articles=("article_id", "count"),
        flesch_score=("flesch_score", "mean"),
        fre_grade=("fre_grade", "mean"),
        smog_score=("smog_score", "mean"),
        lexical_diversity=("lexical_diversity", "mean")
    )
)

# Differences from corpus averages
summary["flesch_score_diff"] = (
    summary["flesch_score"] - corpus_avg["flesch_score"]
)

summary["fre_grade_diff"] = (
    summary["fre_grade"] - corpus_avg["fre_grade"]
)

summary["smog_score_diff"] = (
    summary["smog_score"] - corpus_avg["smog_score"]
)

summary["lexical_diversity_diff"] = (
    summary["lexical_diversity"] - corpus_avg["lexical_diversity"]
)

# Easier/harder interpretation
summary["readability_vs_corpus"] = np.where(
    summary["flesch_score_diff"] > 0,
    "Easier",
    "Harder"
)

# Round values
summary = summary.round(2)

# Corpus reference row
corpus_row = pd.DataFrame({
    "n_articles": [len(df)],
    "flesch_score": [round(df["flesch_score"].mean(), 2)],
    "fre_grade": [round(df["fre_grade"].mean(), 2)],
    "smog_score": [round(df["smog_score"].mean(), 2)],
    "lexical_diversity": [round(df["lexical_diversity"].mean(), 2)],
    "flesch_score_diff": [0],
    "fre_grade_diff": [0],
    "smog_score_diff": [0],
    "lexical_diversity_diff": [0],
    "readability_vs_corpus": ["Corpus Average"]
}, index=["ALL ARTICLES"])

# Sort by readability
summary = summary.sort_values(
    "flesch_score_diff",
    ascending=False
)

# Final table
final_table = pd.concat([corpus_row, summary])

print(final_table)

# Topic	Readability Relative to Corpus
# Comic Books	Easier (+3.68 Flesch)
# Indian History & Society	About Average (+0.44)
# Indian Cinema	Much Easier (+8.31)
# Military Aviation	Slightly Easier (+0.96)
# Chemistry	Much Harder (-16.51)

# This means the most-read topics are not uniformly easier than average.

# %%
# # Recreate UMAP from topic_text
# TODO run this again with trimmed data for final report, then remove since
# this should be in data processing, not analytics
# =====================================================
# MODEL CONFIGURATION
# # =====================================================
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



# embeddings = embedding_model.encode(
#     df["topic_text"].fillna("").tolist(),
#     show_progress_bar=True
# )

# # UMAP projection
# reducer = umap.UMAP(
#      n_neighbors=50,
#     n_components=10,
#     min_dist=0.0,
#     metric="cosine",
#     low_memory=True, # might remove this
#     random_state=42
# )

# umap_embeddings = reducer.fit_transform(embeddings)

# df["umap_x"] = umap_embeddings[:, 0]
# df["umap_y"] = umap_embeddings[:, 1]

# # save embeddings

# np.save(
#     "wiki_embeddings.npy",
#     embeddings
# )

# df.to_parquet(
#     "wikipedia_final_dataset_umap.parquet",
#     index=False
# )


# %%
print(umap_df.shape)
# print(raw_df.shape)

# %%
#Show Major Topics Only # flat figure
print(sns.palettes.SEABORN_PALETTES.keys())
# Show Major Topics Only (excluding "uncategorized")
top_topics = (
    umap_df.loc[umap_df["bertopic_label"] != "Uncategorized", "bertopic_label"]
           .value_counts()
           .head(20)
           .index
)
palette = "tab20"

plot_df = umap_df[umap_df["bertopic_label"].isin(top_topics)]

plt.figure(figsize=(14,10))

sns.scatterplot(
    data=plot_df,
    x="umap_x",
    y="umap_y",
    hue="bertopic_label",
    palette=palette,
    alpha=.7,
    s=30
)

plt.title("UMAP Colored by BERTopic Label")
plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)
plt.show()

# %%
print(umap_df.columns)

# %%
# # pageviews # may not use

# # plt.figure(figsize=(12,10))

# # plt.scatter(
# #     umap_df["umap_x"],
# #     umap_df["umap_y"],
# #     c=umap_df["log_views"],
# #     cmap="viridis",
# #     s=10,
# #     alpha=.7
# # )

# # plt.colorbar(label="Log Views")

# # plt.title("UMAP Colored by Popularity")
# # plt.show()

# fig, ax = plt.subplots(figsize=(12, 10))

# sc = ax.scatter(
#     umap_df.umap_x,
#     umap_df.umap_y,
#     c=umap_df.log_views,
#     cmap="viridis",
#     s=12,
#     alpha=0.7,
#     linewidth=0,
#     vmin=umap_df.log_views.quantile(.01),
#     vmax=umap_df.log_views.quantile(.99)
# )



# ax.set_title("Content Space Colored by Readership",
#              fontsize=16, fontweight="bold")

# ax.set_xticks([])
# ax.set_yticks([])
# ax.set_xlabel("")
# ax.set_ylabel("")

# for spine in ax.spines.values():
#     spine.set_visible(False)

# cbar = plt.colorbar(sc, ax=ax, shrink=.85)
# cbar.set_label("Log Page Views")

# plt.tight_layout()
# plt.show()

# %%
# top 90% most readable articles umap # flat figure

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

TOP_PERCENTILE = 0.90
N_TOPIC_LABELS = 12

# --------------------------------------------------
# TOP ARTICLES
# --------------------------------------------------

threshold = umap_df["overall_score"].quantile(TOP_PERCENTILE)

top_articles = umap_df[
    umap_df["overall_score"] >= threshold
]

# --------------------------------------------------
# TOPIC CENTROIDS
# --------------------------------------------------

topic_summary = (
    umap_df.groupby("bertopic_label")
      .agg(
          mean_x=("umap_x", "mean"),
          mean_y=("umap_y", "mean"),
          article_count=("article_id", "count"),
          overall_score=("overall_score", "mean")
      )
      .reset_index()
)

# largest topics only
topic_summary = (
    topic_summary
    .sort_values("article_count", ascending=False)
    .head(N_TOPIC_LABELS)
)



# --------------------------------------------------
# PLOT
# --------------------------------------------------

fig, ax = plt.subplots(
    figsize=(14, 12),
    facecolor="white"
)

# --------------------------------------------------
# ALL ARTICLES
# --------------------------------------------------

ax.scatter(
    umap_df["umap_x"],
    umap_df["umap_y"],
    color="lightgray",
    s=6,
    alpha=0.15,
    rasterized=True
)





# --------------------------------------------------
# HIGH-TRAFFIC ARTICLES
# --------------------------------------------------

vmin = top_articles["overall_score"].quantile(0.10)
vmax = top_articles["overall_score"].quantile(0.90)

sc = ax.scatter(
    top_articles["umap_x"],
    top_articles["umap_y"],
    c=top_articles["overall_score"],
    cmap="plasma",
    s=18,
    alpha=0.9,
    linewidth=0,
    vmin=vmin,
    vmax=vmax
)

# Colorbar
cbar = fig.colorbar(
    sc,
    ax=ax,
    pad=0.02,
    shrink=0.8
)

cbar.set_label(
    "Overall Readability Score",
    fontsize=12,
    fontweight="bold"
)

# --------------------------------------------------
# TOPIC LABELS
# --------------------------------------------------

for _, row in topic_summary.iterrows():

    # shorten long topic labels
    label = str(row["bertopic_label"])

    if len(label) > 40:
        label = label[:40] + "..."

    ax.text(
        row["mean_x"],
        row["mean_y"],
        label,
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.8,
            pad=1.5
        )
    )

from matplotlib.lines import Line2D

legend_elements = [
    Line2D(
        [0], [0],
        marker='o',
        linestyle='',
        label='All Articles',
        markerfacecolor='lightgray',
        markeredgecolor='none',
        markersize=8,
        alpha=0.5
    ),
    Line2D(
        [0], [0],
        marker='o',
        linestyle='',
        label='Top 10% Readability Scores',
        markerfacecolor='#B12A90',
        markeredgecolor='black',
        markeredgewidth=0.4,
        markersize=8
    )
]

ax.legend(
    handles=legend_elements,
    title="Articles",
    loc="upper left",
    frameon=True,
    fancybox=True,
    framealpha=0.95
)
# --------------------------------------------------
# COLORBAR
# --------------------------------------------------

cbar = plt.colorbar

# %%
# # see UMAP with topic differentiation to 20 topics. remove uncategorized # browser figure
plot_df = umap_df[umap_df["bertopic_id"] != -1].copy()

# keep the top 20 topics (20 most numerous)
top_topics = (
    plot_df["bertopic_label"]
      .value_counts()
      .head(20)
      .index
)

hover_cols = [
    "title",
    "bertopic_label",
    "total_views_2015_2025",
    "flesch_score",
    "smog_score",
    "lexical_diversity",
]

plot_df = umap_df[
    umap_df["bertopic_label"].isin(top_topics)
].copy()

custom_cols = [
    "title",
    "bertopic_label",
    "total_views_2015_2025",
    "flesch_score",
    "smog_score",
    "lexical_diversity",
    "num_persons",
    "num_organizations",
    "num_locations",
    "num_events"
]

fig = px.scatter(
    plot_df,
    x="umap_x",
    y="umap_y",
    color="bertopic_label",
    color_discrete_sequence=px.colors.qualitative.Dark24,
    custom_data=custom_cols,
    title="Wikipedia Articles UMAP Projection by BERTopic",
    width=1400,
    height=900
)

fig.update_traces(
    hovertemplate=
        "<b>%{customdata[0]}</b><br><br>" +

        "Topic: %{customdata[1]}<br>" +
        "Views: %{customdata[2]:,.0f}<br><br>" +

        "<b>Readability</b><br>" +
        "Flesch: %{customdata[3]:.2f}<br>" +
        "SMOG: %{customdata[4]:.2f}<br>" +
        "Lexical Diversity: %{customdata[5]:.3f}<br><br>" +

        "<b>Entities</b><br>" +
        "PERSON: %{customdata[6]}<br>" +
        "ORG: %{customdata[7]}<br>" +
        "LOCATION: %{customdata[8]}<br>" +
        "EVENT: %{customdata[9]}<br>" +

        "<extra></extra>"
)


# fig.show(renderer="browser")

# %%
# see data by the number of views in UMAP # may remove this, I like the next cell better


# # Keep only rows with a valid adjusted_views value
# plot_df = umap_df.dropna(subset=["adjusted_views"]).copy()

# plot_df["log_10_views"] = np.log10(
#     plot_df["adjusted_views"] + 1
# )

# # # Helpful derived field
# umap_df["log_10_views"] = np.log10(
#     umap_df["adjusted_views"] + 1
# )

# fig = px.scatter(
#     plot_df,
#     x="umap_x",
#     y="umap_y",
#     color="log_10_views",
#     color_continuous_scale="Viridis",
#     hover_name="title"
# )

# fig.update_layout(showlegend=False)

# fig.show(renderer="browser")

# %%
# Figure 2: Popularity Landscape # i like this one better, easier to see
# Research Question: Are highly viewed articles concentrated in specific semantic regions?

umap_df["view_percentile"] = (
    umap_df["total_views_2015_2025"]
      .rank(pct=True) * 100
)

fig_views = px.scatter(
    umap_df,
    x="umap_x",
    y="umap_y",
    color="view_percentile",
    color_continuous_scale="Turbo",
    hover_name="title",
    hover_data={
        "bertopic_label": True,
        "total_views_2015_2025": ":,",
        "view_percentile": ":.1f",
        "umap_x": False,
        "umap_y": False
    },
    title="Figure 2: Popularity Landscape"
)

fig_views.update_traces(
    marker=dict(
        size=5,
        opacity=0.7
    )
)

fig_views.update_layout(
    template="plotly_white"
)

fig_views.update_coloraxes(
    colorbar_title="Popularity Percentile"
)

fig_views.update_xaxes(
    showticklabels=False,
    showgrid=False,
    title=""
)

fig_views.update_yaxes(
    showticklabels=False,
    showgrid=False,
    title=""
)

# fig_views.show(renderer="browser")


# %%
# Figure 3: Readability Landscape
# Research Question: Do certain semantic regions contain consistently easier or harder articles?

fig_readability = px.scatter(
    umap_df,
    x="umap_x",
    y="umap_y",
    color="overall_score",
    #color_continuous_scale="RdYlGn",
    color_continuous_scale="Spectral",
    hover_name="title",
    hover_data={
        "bertopic_label": True,
        "flesch_score": ":.1f",
        "smog_score": ":.1f",
        "lexical_diversity": ":.3f",
        "umap_x": False,
        "umap_y": False
    },
    title="Readability Landscape"
)

fig_readability.update_traces(
    marker=dict(
        size=5,
        opacity=0.7
    )
)

fig_readability.update_layout(
    template="plotly_white"
)

fig_readability.update_coloraxes(
    colorbar_title="Overall Score"
)

fig_readability.update_xaxes(
    showticklabels=False,
    showgrid=False,
    title=""
)

fig_readability.update_yaxes(
    showticklabels=False,
    showgrid=False,
    title=""
)

# fig_readability.show(renderer="browser")

# %%
# print(umap_df.columns)
# print(umap_df.head)
# print(umap_df[1])

# %%
# Figure 4: Entity Landscape

# fig_persons = px.scatter(
#     df,
#     x="umap_x",
#     y="umap_y",
#     color="num_persons",
#     color_continuous_scale="Plasma",
#     hover_name="title",
#     hover_data={
#         "bertopic_label": True,
#         "num_persons": ":.0f",
#         "num_organizations": ":.0f",
#         "num_locations": ":.0f",
#         "num_events": ":.0f",
#         "umap_x": False,
#         "umap_y": False
#     },
#     title="Figure 4: PERSON Entity Landscape"
# )

# fig_persons.update_traces(
#     marker=dict(
#         size=5,
#         opacity=0.7
#     )
# )

# fig_persons.update_layout(
#     template="plotly_white"
# )

# fig_persons.update_coloraxes(
#     colorbar_title="PERSON Count"
# )

# fig_persons.update_xaxes(
#     showticklabels=False,
#     showgrid=False,
#     title=""
# )

# fig_persons.update_yaxes(
#     showticklabels=False,
#     showgrid=False,
#     title=""
# )

# fig_persons.show(renderer="browser")

# %%
# # Bonus: Create All Entity Variants

# entity_cols = [
#     "num_persons",
#     "num_organizations",
#     "num_locations",
#     "num_events"
# ]

# for col in entity_cols:

#     fig = px.scatter(
#         df,
#         x="umap_x",
#         y="umap_y",
#         color=col,
#         color_continuous_scale="Plasma",
#         hover_name="title",
#         title=f"{col} Across Semantic Space"
#     )

#     fig.update_traces(
#         marker=dict(size=5, opacity=0.7)
#     )

#     fig.show(renderer="browser")

# %%
# extension - case studies
# medical articles readability analysis

# %%
# extension - do stuff with outliers
#print(outliers_df)
# outliers_df.to_csv("outliers.csv", index=False)

# Main findings
# The Flesch calculation is the dominant issue. Nearly every record has a negative Flesch score, including an extreme minimum of-2,419.50.
# SMOG overlaps with Flesch for 110 records. These records have both a negative Flesch score and a SMOG score of at least 30.
# The distributions are strongly right-skewed. For example, mean views are 193,434, but the median is only 41,165. Mean word count is 4,110, versus a median of 2,237.
# Lexical diversity is not an outlier problem. All values fall within the required interval of greater than 0 through 1.
# Some extreme readability scores could reflect text-processing problems, such as lists, tables, names, fragments, non-English text, or incorrect sentence and syllable detection rather than genuinely unreadable prose.

# %%
# I want to look at the outliers from the original dataset and check if there are any patterns #TODO later if time

# outliers_df["log_views"] = np.log1p(outliers_df["total_views_2015_2025"])

# high_cutoff = outliers_df["log_views"].quantile(0.99)
# low_cutoff = outliers_df["log_views"].quantile(0.01)

# high_outliers = outliers_df[outliers_df["log_views"] >= high_cutoff].copy()
# low_outliers = outliers_df[outliers_df["log_views"] <= low_cutoff].copy()

# print(f"High-view outliers: {len(high_outliers)}")
# print(f"Low-view outliers: {len(low_outliers)}")

# features = [
#     "flesch_score",
#     "smog_score",
#     "lexical_diversity",
#     "total_entities"
# ]

# comparison = pd.DataFrame({
#     "All Articles": outliers_df[features].mean(),
#     "Top 1%": high_outliers[features].mean(),
#     "Bottom 1%": low_outliers[features].mean()
# })

# print(comparison.round(2))

# Highly viewed articles tend to use a smaller, more concentrated vocabulary than low-viewed articles.


# %%
# extension - coordinate data map 
# use full data and not chopped one

# %%
# # Recreate UMAP from raw data topic_text
# raw data did not work well, use outliers only
# create new UMAP with raw data that includes non-dropped rows - make sure to rename outputs so doesnt overwrite
# =====================================================
# MODEL CONFIGURATION
# =====================================================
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

# outlier_embeddings = embedding_model.encode(
#     outliers_df["topic_text"].fillna("").tolist(),
#     show_progress_bar=True
# )

# # UMAP projection
# reducer = umap.UMAP(
#      n_neighbors=5,
#     n_components=5,
#     min_dist=0.0,
#     metric="cosine",
#     low_memory=True, # might remove this
#     random_state=42
# )

# outlier_umap_embeddings = reducer.fit_transform(outlier_embeddings)

# outliers_df["umap_x"] = outlier_umap_embeddings[:, 0]
# outliers_df["umap_y"] = outlier_umap_embeddings[:, 1]

# # save embeddings

# np.save(
#     "outlier_wiki_embeddings.npy",
#     outlier_umap_embeddings
# )
# outliers_df.to_parquet(
#     "outlier_wikipedia_final_dataset_umap.parquet",
#     index=False
# )


# %%
# reload raw embeddings (outlier DF)
# outliers_df = pd.read_parquet(
#     "outlier_wikipedia_final_dataset_umap.parquet"
# )
# outliers_df["log_views"] = np.log10(outliers_df["total_views_2015_2025"] + 1)

# # flech grade level calculated from FRE
# outliers_df["fre_grade"] = (206.835 - outliers_df["flesch_score"]) / 12.85
# # normalize views by article age
# outliers_df['adjusted_views'] = (outliers_df['total_views_2015_2025'] /np.sqrt(outliers_df['article_age_days']))
# # logarithmic views for later processing
# outliers_df["log_views"] = np.log1p(outliers_df["total_views_2015_2025"])
# outliers_df["overall_score"] = (
#     0.4 * zscore(outliers_df["fre_grade"]) +
#     0.3 * (-zscore(outliers_df["smog_score"])) +
#     0.3 * zscore(outliers_df["lexical_diversity"])
# )
# # umap_df["overall_score"] = (
# #     0.4 * zscore(umap_df["fre_grade"]) +
# #     0.3 * (-zscore(umap_df["smog_score"])) +
# #     0.3 * zscore(umap_df["lexical_diversity"])
# # )
# outlier_umap_embeddings = np.load(
#     "outlier_wiki_embeddings.npy"
# )


# fig_readability = px.scatter(
#     outliers_df,
#     x="umap_x",
#     y="umap_y",
#     color="overall_score",
#     color_continuous_scale="purples",
#     hover_name="title",
#     hover_data={
#         "bertopic_label": True,
#         "flesch_score": ":.1f",
#         "smog_score": ":.1f",
#         "lexical_diversity": ":.3f",
#         "umap_x": False,
#         "umap_y": False
#     },
#     title="Outlier Readability Landscape"
# )

# fig_readability.update_traces(
#     marker=dict(
#         size=10,
#         opacity=0.7
#     )
# )

# fig_readability.update_layout(
#     template="plotly_white"
# )

# fig_readability.update_coloraxes(
#     colorbar_title="Overall Score"
# )

# fig_readability.update_xaxes(
#     showticklabels=False,
#     showgrid=False,
#     title=""
# )

# fig_readability.update_yaxes(
#     showticklabels=False,
#     showgrid=False,
#     title=""
# )

# fig_readability.show(renderer="browser")


