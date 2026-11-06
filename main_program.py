import asyncio
import pandas as pd
from pathlib import Path

from collect_articles import (
    collect_candidates
)

from collect_pageviews import get_total_views, collect_pageviews

from collect_text import (
    collect_text,
    stratify
)

from config import stratify_actual, stratify_estimated
from nlp_processing import (
    readability,
    extract_entities,
    lexical_diversity,
)

from collect_metadata import (
    
    collect_metadata)

from geography import(get_location_info, country_to_continent)

from bertopic_modeling import (
    run_bertopic
)

# TODO add progress for each of the async functions, so that we can see how many articles have been processed so far with NLP methods

async def main():
    
    Path("data").mkdir(exist_ok=True)
    Path("data/interim").mkdir(exist_ok=True)
    Path("data/raw").mkdir(exist_ok=True)
    Path("data/processed").mkdir(exist_ok=True)

    print(
        "Collecting candidates..."
    )
    df = await collect_candidates(
    limit=2000
    )

    # change this to oversample so that we can stratify later
    sample = stratify_estimated(
    df,
    short_target=200,
    medium_target=200,
    # long target may need to be larger than the others, there are fewer long articles
    long_target=1000
)

    # print(sample.head())

    
    print("Downloading article text...")

    sample = await collect_text(sample)
    print(
    "Re-stratifying using actual word counts..."
    )

    sample = stratify_actual(
        sample,
        short_target=20,
        medium_target=20,
        long_target=20
    )
    # print("\nArticle text diagnostics:")

    # print("Rows:", len(sample))

    # print(
    #     "Non-null article_text:",
    #     sample["article_text"].notna().sum()
    # )

    # print(
    #     "Null article_text:",
    #     sample["article_text"].isna().sum()
    # )

#     print(
#         sample["title"]
#         .head(20)
#         .tolist()
# )

    # print(
    #     sample[
    #         ["title", "word_count"]
    #     ].head()
    # )

#     print(
#     sample["article_text"]
#     .head()
#     .tolist()
# )

    sample = sample.dropna(
        subset=["article_text"]
    )

    sample["article_text"] = (
        sample["article_text"]
        .astype(str)
    )
    
    sample = sample[
    sample["article_text"].str.len() > 0
    ]
   

    sample.to_parquet(
        "data/interim/"
        "stratified_sample.parquet"
    )

    # metadata collection
    
    sample = await collect_metadata(sample)


    countries = []
    states = []
    counties = []
    cities = []

    for _, row in sample.iterrows():

        loc = get_location_info(
            row["latitude"],
            row["longitude"]
        )

        countries.append(
            loc["country"]
        )

        states.append(
            loc["state"]
        )

        counties.append(
            loc["county"]
        )

        cities.append(
            loc["city"]
            )

    sample["country"] = countries
    sample["state"] = states
    sample["county"] = counties
    sample["city"] = cities
    sample["continent"] = (
    sample["country"]
    .apply(
        country_to_continent
    )
)
    # pageviews collection
    sample = await collect_pageviews(sample)

    sample["topic_text"] = (
        sample["article_text"]
        .apply(
            lambda x:
            " ".join(
                x.split()[:250]
            )
        )
    )   

    flesch = []
    smog = []
    persons = []
    orgs = []
    locations = []
    products = []
    events = []

    for text in sample["article_text"]:

        r = readability(text)

        e = extract_entities(text)

        flesch.append(
            r["flesch"]
        )

        smog.append(
            r["smog"]
        )

        persons.append(
            e["persons"]
        )

        orgs.append(
            e["organizations"]
        )

        locations.append(
            e["locations"]
        )

        products.append(
            e["products"]
        )

        events.append(
            e["events"]
        )

    sample["flesch_score"] = flesch
    sample["smog_score"] = smog
    sample["lexical_diversity"] = (
        sample["article_text"]
        .apply(lexical_diversity)
    )

    sample["persons"] = persons
    sample["organizations"] = orgs
    sample["locations"] = locations
    sample["products"] = products
    sample["events"] = events
    sample["num_persons"] = (
        sample["persons"]
        .apply(len)
    )
    sample["num_organizations"] = (
        sample["organizations"]
        .apply(len)
    )
    sample["num_locations"] = (
        sample["locations"]
        .apply(len)
    )
    sample["num_products"] = (
        sample["products"]
        .apply(len)
    )
    sample["num_events"] = (
        sample["events"]
        .apply(len)
    )

    sample["contributors_per_year"] = (
        sample["unique_contributors"]
        /
        (sample["article_age_days"] / 365.25)
)


    documents = (
        sample["topic_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    documents = [
        d.strip()
        for d in documents
        if d.strip()
    ]

    print(
        f"Documents for BERTopic: "
        f"{len(documents)}"
    )


    sample = run_bertopic(
        sample
    )
    
    # TODO move this somewhere else 
    
    def fix_mojibake(value):

        if not isinstance(value, str):
            return value

        suspicious_markers = (
            "Ã",
            "Â",
            "â€",
            "Å",
            "ð",
        )

        if not any(marker in value for marker in suspicious_markers):
            return value

        repairs = []

        # UTF‑8 interpreted as Latin‑1
        try:
            repairs.append(
                value.encode("latin1").decode("utf-8")
            )
        except Exception:
            pass

        # UTF‑8 interpreted as cp1252
        try:
            repairs.append(
                value.encode("cp1252").decode("utf-8")
            )
        except Exception:
            pass

        for repaired in repairs:

            if (
                repaired.count("Ã")
                + repaired.count("Â")
                + repaired.count("Å")
            ) < (
                value.count("Ã")
                + value.count("Â")
                + value.count("Å")
            ):
                return repaired

        return value

    sample = sample.map(
        fix_mojibake
    )


    for col in sample.columns:

        bad_rows = sample[
            sample[col]
            .astype(str)
            .str.contains(
                r"Ã|Â|Å",
                regex=True,
                na=False
            )
        ]

        if len(bad_rows) > 0:
            print(
                f"Possible mojibake in {col}:"
            )
            print(
                bad_rows[col].head()
            )


    export_df = sample.drop(
        columns=[
            "article_text",
            "topic_text",
            "article_size",
            "estimated_words",
        ],
        errors="ignore"
    )

    export_df.to_parquet(
      "data/processed/"
      "wikipedia_analytics.parquet"
    )
    

    export_df.to_csv(
      "data/processed/"
      "wikipedia_analytics.csv",
      index=False,
      encoding="utf-8-sig"
    )

if __name__ == "__main__":

    asyncio.run(main())