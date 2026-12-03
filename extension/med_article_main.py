import asyncio
import pandas as pd
from pathlib import Path
import time
from datetime import timedelta
from collect_articles import (collect_candidates, stratify_estimated, stratify_actual, collect_text,
                              collect_pageviews, collect_metadata)
from config import ( 
        LONG_SIZE_THRESHOLD, OVERSAMPLE_FACTOR_LONG, SHORT_MIN, SHORT_MAX, MEDIUM_MIN, MEDIUM_MAX, 
        LONG_MIN, SHORT_TARGET, MEDIUM_TARGET, LONG_TARGET, OVERSAMPLE_FACTOR, CANDIDATE_LIMIT)
# from collect_pageviews import collect_pageviews
from nlp_processing import (readability, lexical_diversity, extract_entities_batch)
# from collect_metadata import (collect_metadata)
from geography import(get_location_info, country_to_continent)
import logging

async def main():

   
    # for each article in dataframe, collect same data as project
    
    # import csv file
 
    # loop attempts to collect the correct amount of articles to ensure each bucket is filled
    for attempt in range(1, MAX_RETRIES + 1):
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



    sample = sample.dropna(subset=["article_text"])
    sample["article_text"] = (sample["article_text"].astype(str))
    sample = sample[sample["article_text"].str.len() > 0]
    
    # collect metadata
    sample = await collect_metadata(sample)
    
    # pageviews stage
    sample = await collect_pageviews(sample)
    
    # NLP stage

    flesch = []
    smog = []
    lexical_scores = []

    NER_WORD_LIMIT = 1500

    # Prepare shortened texts for NER and TTR
    ner_texts = [
        " ".join(
            text.split()[:NER_WORD_LIMIT])
        for text in sample["article_text"]]

    # Readability 
    for i, text in enumerate(
        sample["article_text"],
        start=1):

        t0 = time.perf_counter()
        r = readability(text)

        readability_time += (
            time.perf_counter() - t0)

        flesch.append(
            r["flesch"])

        smog.append(
            r["smog"])

        lexical_scores.append(
            lexical_diversity(ner_texts))

    # Batch NER
    t0 = time.perf_counter()
    entities = extract_entities_batch(ner_texts)
    entity_time = (time.perf_counter() - t0)

    # NER results
    persons = [
        e["persons"]
        for e in entities]

    orgs = [
        e["organizations"]
        for e in entities]

    locations = [
        e["locations"]
        for e in entities]

    events = [
        e["events"]
        for e in entities]

    # Store results
    sample["flesch_score"] = flesch
    sample["smog_score"] = smog
    sample["lexical_diversity"] = lexical_scores

    sample["persons"] = persons
    sample["organizations"] = orgs
    sample["locations"] = locations
    sample["events"] = events

    sample["num_persons"] = (
        sample["persons"]
        .apply(len))

    sample["num_organizations"] = (
        sample["organizations"]
        .apply(len))

    sample["num_locations"] = (
        sample["locations"]
        .apply(len))

    sample["num_events"] = (
        sample["events"]
        .apply(len))
    sample["total_entities"] = (
        sample["num_persons"]
        + sample["num_organizations"]
        + sample["num_locations"]
        + sample["num_events"])

    # Topic text for bertopic
    sample["topic_text"] = (
        sample["article_text"]
        .apply(
            lambda x:
            " ".join(
                x.split()[:250])))

    
    # final export dataframe
    final_df = sample.drop(
            columns=[
                "article_text",
                "article_size",
                "estimated_words",
            ],
            errors="ignore")  

    final_df.to_csv(
    "extension/"
    "med_analytics.csv",
    index=False,
    encoding="utf-8-sig")
   
    return final_df

if __name__ == "__main__":
    asyncio.run(main())
    