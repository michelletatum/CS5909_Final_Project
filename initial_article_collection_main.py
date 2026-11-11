import asyncio
import pandas as pd
from pathlib import Path
import time
from datetime import timedelta

from collect_articles import (collect_candidates, stratify_estimated, stratify_actual, collect_text)
from config import (
        ACTION_API, HEADERS, 
        LONG_SIZE_THRESHOLD, OVERSAMPLE_FACTOR_LONG, SHORT_MIN, SHORT_MAX, MEDIUM_MIN, MEDIUM_MAX, 
        LONG_MIN, SHORT_TARGET, MEDIUM_TARGET, LONG_TARGET, OVERSAMPLE_FACTOR, CANDIDATE_LIMIT)
from collect_pageviews import collect_pageviews

from nlp_processing import (readability, lexical_diversity, extract_entities_batch)

from collect_metadata import (collect_metadata)

from geography import(get_location_info, country_to_continent)
import logging
from pathlib import Path

#Logging
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)-8s | "
        "%(message)s"),
    handlers=[
        logging.FileHandler(
            "logs/wiki_collection.log",
            encoding="utf-8"),
        logging.StreamHandler()])
logger = logging.getLogger(__name__)

def elapsed(start_time):
    seconds = time.perf_counter() - start_time
    return str(timedelta(seconds=round(seconds)))

async def main():
    pipeline_start = time.perf_counter()
    MAX_RETRIES = 10
    all_articles = pd.DataFrame()
 
    # loop attempts to collect the correct amount of articles to ensure each bucket is filled
    for attempt in range(1, MAX_RETRIES + 1):
        logger.info(f"\n=== Collection Pass "f"{attempt}/{MAX_RETRIES} ===")

        
        if attempt == 1:
            candidate_limit = CANDIDATE_LIMIT
        else:
            candidate_limit = max(
                100,
                deficit * 100)

        logger.info(f"Retry candidate limit: "f"{candidate_limit}")
        
        # collect candidates
        logger.info("Collecting candidates...")
        start = time.perf_counter()      
        df = await collect_candidates(limit=candidate_limit)
        logger.info(f"Candidate collection completed in "f"{elapsed(start)}")

        # Stratify candidates based on estimated word counts
        start = time.perf_counter()
        sample = stratify_estimated(df,
            short_target=SHORT_TARGET*OVERSAMPLE_FACTOR,
            medium_target=MEDIUM_TARGET*OVERSAMPLE_FACTOR,
            # long target may need to be larger than the others, there are fewer long articles
            long_target=LONG_TARGET*OVERSAMPLE_FACTOR_LONG)
        logger.info( f"Estimated stratification completed in "f"{elapsed(start)}")

        # Download article text
        logger.info("Downloading article text...")
        start = time.perf_counter()       
        sample = await collect_text(sample)
        logger.info(f"Text collection completed in "f"{elapsed(start)}")
        
        # Accumulate results
        all_articles = pd.concat([all_articles, sample],ignore_index=True)

        # Remove duplicate articles
        if "article_id" in all_articles.columns:
            before = len(all_articles)
            all_articles = (all_articles.drop_duplicates(subset="article_id").reset_index(drop=True))

            removed = before - len(all_articles)
            if removed: logger.info(f"Removed {removed} "f"duplicates")

        # Count actual long articles
        actual_long_count = (all_articles["word_count"]>= LONG_MIN).sum()
        estimated_long = (sample["article_size"] >= LONG_SIZE_THRESHOLD).sum()
        actual_long = (sample["word_count"] >= LONG_MIN).sum()
        
        logger.info(f"Long precision: "f"{actual_long}/{estimated_long} "f"({actual_long / estimated_long:.1%})")
        logger.info(f"Actual long articles available: "f"{actual_long_count}/{LONG_TARGET}")

        # Success condition
        if actual_long_count >= LONG_TARGET:
            logger.info("Long-article target reached.")
            break

        # Failure condition
        if attempt >= MAX_RETRIES:
            raise RuntimeError(
                "Unable to reach long article "
                f"target after "
                f"{MAX_RETRIES} retries. "
                f"Found "
                f"{actual_long_count}/"
                f"{LONG_TARGET}.")

        deficit = (LONG_TARGET - actual_long_count)

        logger.warning(f"Need {deficit} more long "f"articles. Retrying...")

    logger.info("\nRe-stratifying using actual ""word counts...")

    start = time.perf_counter()

    logger.info("\nAccumulated pool summary")
    logger.info(f"Total articles: "f"{len(all_articles):,}")
    logger.info(f"Short candidates: "f"{((all_articles['word_count'] >= SHORT_MIN) &(all_articles['word_count'] < SHORT_MAX)).sum():,}")
    logger.info(f"Medium candidates: "f"{((all_articles['word_count'] >= MEDIUM_MIN) &(all_articles['word_count'] < MEDIUM_MAX)).sum():,}")
    logger.info(f"Long candidates: "f"{(all_articles['word_count'] >= LONG_MIN).sum():,}")

    sample = stratify_actual(all_articles,
        short_target=SHORT_TARGET,
        medium_target=MEDIUM_TARGET,
        long_target=LONG_TARGET)

    logger.info(f"Actual stratification completed in "f"{elapsed(start)}")

    sample = sample.dropna(subset=["article_text"])
    sample["article_text"] = (sample["article_text"].astype(str))
    sample = sample[sample["article_text"].str.len() > 0]
    
    sample = await collect_metadata(sample)
    logger.info(f"Metadata collection completed in "f"{elapsed(start)}")

    # countries = []
    # states = []
    # counties = []
    # cities = []
    
    # geolocation stage
    location_map = {}
    unique_coords = (
        sample[
            ["latitude", "longitude"]
        ]
        .dropna()
        .drop_duplicates()
    )
    logger.info("Unique coordinates to geocode: %s",len(unique_coords))
    for _, row in unique_coords.iterrows():

        lat = row["latitude"]
        lon = row["longitude"]

        key = (
            round(lat, 4),
            round(lon, 4)
        )

        location_map[key] = get_location_info(
            lat,
            lon
        )
    def lookup_location(row):

        lat = row["latitude"]
        lon = row["longitude"]

        if (
            pd.isna(lat)
            or
            pd.isna(lon)
        ):
            return pd.Series({
                "country": None,
                "state": None,
                "county": None,
                "city": None
            })

        key = (
            round(lat, 4),
            round(lon, 4)
        )

        loc = location_map.get(
            key,
            {
                "country": None,
                "state": None,
                "county": None,
                "city": None
            }
        )

        return pd.Series({
            "country": loc["country"],
            "state": loc["state"],
            "county": loc["county"],
            "city": loc["city"]
        })

    sample[
        [
            "country",
            "state",
            "county",
            "city"
        ]
    ] = sample.apply(
        lookup_location,
        axis=1
    )

    sample["continent"] = (
        sample["country"]
        .map(country_to_continent)
    )
    
    # pageviews stage
    start = time.perf_counter()
    sample = await collect_pageviews(sample)
    logger.info(
    f"Pageview collection completed in "
    f"{elapsed(start)}"
    )
    

    # NLP stage
    # ------------------------------------
    # NLP Stage
    # ------------------------------------

    logger.info("Beginning NLP processing")

    start = time.perf_counter()

    readability_time = 0

    flesch = []
    smog = []
    lexical_scores = []

    NER_WORD_LIMIT = 1500

    # Prepare shortened texts for NER
    ner_texts = [
        " ".join(
            text.split()[:NER_WORD_LIMIT]
        )
        for text in sample["article_text"]
    ]

    # ------------------------------------
    # Readability + lexical diversity
    # ------------------------------------

    for i, text in enumerate(
        sample["article_text"],
        start=1
    ):

        t0 = time.perf_counter()

        r = readability(text)

        readability_time += (
            time.perf_counter() - t0
        )

        flesch.append(
            r["flesch"]
        )

        smog.append(
            r["smog"]
        )

        lexical_scores.append(
            lexical_diversity(text)
        )

        if i % 10 == 0:

            logger.info(
                "Processed readability %s/%s articles",
                i,
                len(sample)
            )

    # ------------------------------------
    # Batch NER
    # ------------------------------------

    t0 = time.perf_counter()

    entities = extract_entities_batch(
        ner_texts
    )

    entity_time = (
        time.perf_counter() - t0
    )

    # ------------------------------------
    # Unpack NER results
    # ------------------------------------

    persons = [
        e["persons"]
        for e in entities
    ]

    orgs = [
        e["organizations"]
        for e in entities
    ]

    locations = [
        e["locations"]
        for e in entities
    ]

    # products = [
    #     e["products"]
    #     for e in entities
    # ]

    events = [
        e["events"]
        for e in entities
    ]

    # ------------------------------------
    # Store results
    # ------------------------------------

    sample["flesch_score"] = flesch
    sample["smog_score"] = smog
    sample["lexical_diversity"] = lexical_scores

    sample["persons"] = persons
    sample["organizations"] = orgs
    sample["locations"] = locations
    # sample["products"] = products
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

    # sample["num_products"] = (
    #     sample["products"]
    #     .apply(len)
    # )

    sample["num_events"] = (
        sample["events"]
        .apply(len)
    )

    # ------------------------------------
    # Topic text
    # ------------------------------------

    sample["topic_text"] = (
        sample["article_text"]
        .apply(
            lambda x:
            " ".join(
                x.split()[:250]
            )
        )
    )

    # ------------------------------------
    # Logging
    # ------------------------------------

    logger.info(
        "Readability processing: %.2fs",
        readability_time
    )

    logger.info(
        "Entity extraction: %.2fs",
        entity_time
    )

    logger.info(
        "NLP loop total: %.2fs",
        readability_time
        + entity_time
    )

    logger.info(
        "Average NLP time/article: %.2fs",
        (readability_time + entity_time)
        / len(sample)
    )

    logger.info(
        "NLP tasks completed in %s",
        elapsed(start)
    )

    
    # final export dataframe
    final_df = sample.drop(
            columns=[
                "article_text",
                "article_size",
                "estimated_words",
            ],
            errors="ignore"
        )
        

    final_df.to_csv(
    "data/processed/"
    "wikipedia_analytics.csv",
    index=False,
    encoding="utf-8-sig")
    
    logger.info(
            f"Initial Article Collection completed in "
            f"{elapsed(pipeline_start)}"
            )
    
    logger.info("Export rows: %s",len(final_df))
    logger.info("Columns: %s",len(final_df.columns))
    logger.info("Missing coordinates: %s",sample["latitude"].isna().sum())
    logger.info("Articles with locations: %s",sample["country"].notna().sum())

    return final_df

if __name__ == "__main__":

    asyncio.run(main())
    
    
    
    

# for _, row in sample.iterrows():
    
#         loc = get_location_info(
#             row["latitude"],
#             row["longitude"]
#         )
    
#         countries.append(
#             loc["country"]
#         )
    
#         states.append(
#             loc["state"]
#         )
    
#         counties.append(
#             loc["county"]
#         )
    
#         cities.append(
#             loc["city"]
#             )
    
#     sample["country"] = countries
#     sample["state"] = states
#     sample["county"] = counties
#     sample["city"] = cities
#     sample["continent"] = (
#     sample["country"]
#     .apply(
#         country_to_continent
#     )
#     )
    
    
    #     # NLP stage 
    # flesch = []
    # smog = []
    # persons = []
    # orgs = []
    # locations = []
    # products = []
    # events = []
    
    # start = time.perf_counter()
    # logger.info("Beginning NLP processing")

    # for text in sample["article_text"]:
    #     r = readability(text)
    #     e = extract_entities(text)
    #     flesch.append(
    #         r["flesch"]
    #     )
    #     smog.append(
    #         r["smog"]
    #     )
    #     persons.append(
    #         e["persons"]
    #     )
    #     orgs.append(
    #         e["organizations"]
    #     )
    #     locations.append(
    #         e["locations"]
    #     )
    #     products.append(e["products"])
    #     events.append(e["events"])
    
    # sample["flesch_score"] = flesch
    # sample["smog_score"] = smog
    # sample["lexical_diversity"] = (
    #     sample["article_text"]
    #     .apply(lexical_diversity)
    # )
    
    # sample["persons"] = persons
    # sample["organizations"] = orgs
    # sample["locations"] = locations
    # sample["products"] = products
    # sample["events"] = events
    # sample["num_persons"] = (
    #     sample["persons"]
    #     .apply(len)
    # )
    # sample["num_organizations"] = (
    #     sample["organizations"]
    #     .apply(len)
    # )
    # sample["num_locations"] = (
    #     sample["locations"]
    #     .apply(len)
    # )
    # sample["num_products"] = (
    #     sample["products"]
    #     .apply(len)
    # )
    # sample["num_events"] = (
    #     sample["events"]
    #     .apply(len)
    # )

    # sample["topic_text"] = (
    #     sample["article_text"]
    #     .apply(
    #         lambda x:
    #         " ".join(
    #             x.split()[:250]
    #         )
    #     )
    # )   