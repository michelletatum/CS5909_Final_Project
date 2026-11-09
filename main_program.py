import asyncio
import pandas as pd
from pathlib import Path
import time
from datetime import timedelta

from collect_articles import (
    collect_candidates
)

from collect_pageviews import collect_pageviews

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

def elapsed(start_time):

    seconds = time.perf_counter() - start_time

    return str(
        timedelta(
            seconds=round(seconds)
        )
    )

# TODO add progress for each of the async functions, so that we can see how many articles have been processed so far with NLP methods

async def main():
    pipeline_start = time.perf_counter()
    Path("data").mkdir(exist_ok=True)
    Path("data/interim").mkdir(exist_ok=True)
    Path("data/raw").mkdir(exist_ok=True)
    Path("data/processed").mkdir(exist_ok=True)

    print("Collecting candidates...")
    start = time.perf_counter()
    
    df = await collect_candidates(
    limit=15000
    )
    print(f"Candidate collection completed in "f"{elapsed(start)}")
    
    df.to_parquet(
    "data/interim/candidates.parquet")
    

    # change this to oversample so that we can stratify later
    start = time.perf_counter()

    sample = stratify_estimated(
    df,
    short_target=2500,
    medium_target=2500,
    # long target may need to be larger than the others, there are fewer long articles
    long_target=3500)
    print( f"Estimated stratification completed in "f"{elapsed(start)}")


    print("Downloading article text...")
    start = time.perf_counter()
    
    # sample = await collect_text(sample)
    sample = await collect_text(sample)

    print(
        f"Text collection completed in "
        f"{elapsed(start)}"
)

    # print(
    #     "Non-null article_text:",
    #     sample["article_text"]
    #     .notna()
    #     .sum()
    # )

    # print(
    #     "Null article_text:",
    #     sample["article_text"]
    #     .isna()
    #     .sum()
    # )

    # print(
    #     sample["word_count"]
    #     .describe()
    # )

    
    sample.to_parquet(
    "data/interim/text_collected.parquet"
)
    
    print(
    "Re-stratifying using actual word counts..."
    )

    start = time.perf_counter()

    sample = stratify_actual(
        sample,
        short_target=500,
        medium_target=500,
        long_target=500
    )
    print(
        f"Actual stratification completed in "
        f"{elapsed(start)}"
    )
    
    print(
    sample["word_count"]
    .describe()
)
    print(
        sample.groupby(
            pd.cut(
                sample["word_count"],
                [300,1500,5000,float("inf")]
            )
        )
        .size()
    )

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
    start = time.perf_counter()
    sample = await collect_metadata(sample)
    print(
        f"Metadata collection completed in "
        f"{elapsed(start)}"
)
    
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
    start = time.perf_counter()
    sample = await collect_pageviews(sample)
    print(
    f"Pageview collection completed in "
    f"{elapsed(start)}"
)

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

    start = time.perf_counter()

    sample = run_bertopic(
        sample
    )
    
    print(
    f"BERTopic completed in "
    f"{elapsed(start)}"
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

    sample = sample.map(fix_mojibake)

    # for col in sample.columns:

    #     bad_rows = sample[
    #         sample[col]
    #         .astype(str)
    #         .str.contains(
    #             r"Ã|Â|Å",
    #             regex=True,
    #             na=False
    #         )
    #     ]

    #     # if len(bad_rows) > 0:
    #     #     print(
    #     #         f"Possible mojibake in {col}:"
    #     #     )
    #     #     print(
    #     #         bad_rows[col].head()
    #     #     )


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
    print(
    f"\nTOTAL PIPELINE TIME: "
    f"{elapsed(pipeline_start)}"
)

if __name__ == "__main__":

    asyncio.run(main())