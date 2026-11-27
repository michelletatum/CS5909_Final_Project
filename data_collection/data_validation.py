# select a random set of 100 articles from given file. Output into new csv with 
# article title, flesch, smog, lexical diversity, named entities, 
# BERTopic topic. enter empty columns for planned hand calculations of the same data

import pandas as pd

INPUT_FILE = "data/processed/wikipedia_final_dataset.csv"
OUTPUT_FILE = "data/processed/validation_100_articles.csv"

import pandas as pd

def fix_encoding(text):
    if isinstance(text, str):
        try:
            return text.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
    return text

df = pd.read_csv(INPUT_FILE, encoding="utf-8")

# Remove exact duplicate rows
df = df.drop_duplicates(subset="article_id")
total_rows_pre = df.shape[0]

# remove outliers
df = df[(df["flesch_score"] >= -100) & (df["flesch_score"] <= 121)].copy() # negative outliers are valid but huge num neg values skews data
df = df[(df["smog_score"] > 5) &(df["smog_score"] < 150)].copy() # less than 30 sentences is not valid, but did not account for this
df = df[(df["lexical_diversity"] > 0) &(df["lexical_diversity"] <= 1)].copy() # should be between 0 and 1


# Fix only the title column
df["title"] = df["title"].apply(fix_encoding)

# Randomly select 100 articles
sample_df = df.sample(
    n=min(100, len(df)),
    #random_state=42
).reset_index(drop=True)

# Keep only the existing calculated columns
output_df = pd.DataFrame({
    "article_title": sample_df["title"],
    "article_url": sample_df["article_url"],
    "word_count": sample_df["word_count"],
    "flesch": sample_df["flesch_score"],
    "smog": sample_df["smog_score"],
    "lexical_diversity": sample_df["lexical_diversity"],
    "num_persons": sample_df["num_persons"],
    "num_organizations": sample_df["num_organizations"],
    "num_locations": sample_df["num_locations"],
    "num_events": sample_df["num_events"],
    "total_entities": sample_df["total_entities"],
    "bertopic_label": sample_df["bertopic_label"],

    # Empty columns for hand calculations
    "manual_word_count": "",
    "manual_flesch": "",
    "manual_smog": "",
    "manual_lexical_diversity": "",
    "manual_num_persons": "",
    "manual_num_organizations": "",
    "manual_num_events": "",
    "manual_total_entities": "",
    "manual_BERTopic_topic": ""
})

output_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print(f"Saved {len(output_df)} articles to {OUTPUT_FILE}")