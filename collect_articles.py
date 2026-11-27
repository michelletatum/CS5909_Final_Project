import aiohttp
import asyncio
import pandas as pd
import logging
from config import (ACTION_API, CANDIDATE_LIMIT, 
                    HEADERS, REST_BASE, OVERSAMPLE_FACTOR_LONG, 
                    SHORT_MIN, SHORT_MAX, MEDIUM_MIN, MEDIUM_MAX, 
                    LONG_MIN, SHORT_TARGET, MEDIUM_TARGET, 
                    LONG_TARGET, LONG_SIZE_THRESHOLD)
from config import HEADERS

logger = logging.getLogger(__name__)

async def get_random_pages(session):
    """
    Collects 50 random pages using
    the Wikipedia Action API.

    Args:
        session (ClientSession): Action API session

    Returns:
        json with random articles
        return none if status not 200 (success)
    """
    params = {
        "action": "query",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": 50,
        "prop": "info",
        "format": "json",
        "formatversion": 2}

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS) as r:

        if r.status != 200:
            return None

        return await r.json()

async def collect_candidates(limit=CANDIDATE_LIMIT):
    """
    While limit has not been reached, collect random articles with Wikimedia Action API. 
    If data is unavailable or returns empty, move on. Retain article ID, name, length (bytes).
    Wait 1 second between accessing API call to avoid rate limiting.
    Append pages to dataframe and assign new column "estimate words", using bytes / 6. 

    Args:
        limit (int): num articles to collect. Defaults to CANDIDATE_LIMIT.

    Returns:
        dataframe: dataframe containing random articles up to article limit
    """
    pages = []
    
    async with aiohttp.ClientSession(headers=HEADERS) as session:
        while len(pages) < limit:
            data = await get_random_pages(session)

            if not data:
                continue
            if "query" not in data:
                continue

            query_pages = (data["query"]["pages"])

            for p in query_pages:
                if "length" not in p:
                    continue

                pages.append({
                    "article_id":
                        p["pageid"],
                    "title":
                        p["title"],
                    "article_size":
                        p["length"]})

                if len(pages) >= limit:
                    break
            await asyncio.sleep(1)

    df = pd.DataFrame(pages)
    df["estimated_words"] = (df["article_size"] / 6).astype(int)
    return df

def stratify_estimated(
    df,
    short_target=SHORT_TARGET,
    medium_target=MEDIUM_TARGET,
    long_target=LONG_TARGET,
    random_state=42):
    """
    Stratify Wikipedia articles using article_size (bytes)
    as a proxy for word count.

    Assumption:
        estimated_words = article_size / 6
    """
    # Estimate word counts from article size
    df = df.copy()

    df["estimated_words"] = (
        df["article_size"] / 6).astype(int)

    # Short articles
    short_df = df[
        (df["estimated_words"] >= SHORT_MIN)
        &
        (df["estimated_words"] < SHORT_MAX)]

    # Medium articles
    medium_df = df[
        (df["estimated_words"] >= MEDIUM_MIN)
        &
        (df["estimated_words"] < MEDIUM_MAX)]

    long_df = df[
        df["article_size"] >= LONG_SIZE_THRESHOLD]
    
    # long_df = df[
    #     df["estimated_words"] >= LONG_MIN]

    logger.info(f"Short articles available: {len(short_df):,}")
    logger.info(f"Medium articles available: {len(medium_df):,}")
    logger.info(f"Long articles available: {len(long_df):,}")

    # Sample from each bucket
    short_n = min(short_target, len(short_df))
    medium_n = min(medium_target, len(medium_df))
    long_n = min(long_target * OVERSAMPLE_FACTOR_LONG,len(long_df)
)


    logger.info(f"Sampling {short_n} short articles")
    logger.info(f"Sampling {medium_n} medium articles")
    logger.info(f"Sampling {long_n} long articles")

    short_sample = short_df.sample(
        n=short_n,
        random_state=random_state
    )

    medium_sample = medium_df.sample(
        n=medium_n,
        random_state=random_state
    )

# Handle case where there are no long articles
    if long_n > 0:
        long_sample = long_df.sample(
            n=long_n,
            random_state=random_state
        )
    else:
        long_sample = pd.DataFrame(columns=df.columns)
        # Combine samples
        

    # Shuffle final dataset
    sample = pd.concat([
    short_sample,
    medium_sample,
    long_sample])
    
    sample = sample.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    logger.info(
        f"Final sample size: {len(sample):,}"
    )

    return sample

def stratify_actual(
    df,
    short_target=SHORT_TARGET,
    medium_target=MEDIUM_TARGET,
    long_target=LONG_TARGET,
    random_state=42
):
    """
    Final stratification using actual word counts.
    """
    short_df = df[(df["word_count"] >= SHORT_MIN)&(df["word_count"] < SHORT_MAX)]
    medium_df = df[(df["word_count"] >= MEDIUM_MIN)&(df["word_count"] < MEDIUM_MAX)]
    long_df = df[df["word_count"] >= LONG_MIN]

    logger.info(f"Actual short articles: {len(short_df)}")
    logger.info(f"Actual medium articles: {len(medium_df)}")
    logger.info(f"Actual long articles: {len(long_df)}")
    
    short_n = min(
        short_target,
        len(short_df))

    medium_n = min(
        medium_target,
        len(medium_df))

    long_n = min(
        long_target,
        len(long_df))

    short_sample = short_df.sample(
        n=short_n,
        random_state=random_state)

    medium_sample = medium_df.sample(
        n=medium_n,
        random_state=random_state)

    long_sample = long_df.sample(
        n=long_n,
        random_state=random_state)

    final_df = pd.concat([
        short_sample,
        medium_sample,
        long_sample])

    final_df = final_df.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    logger.info(f"Final sample size: {len(final_df)}")

    return final_df

async def fetch_text(session, title):
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "titles": title,
        "format": "json",
        "formatversion": 2}

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS) as r:

        if r.status == 429:
            retry_after = int(
                r.headers.get(
                    "Retry-After",
                    "10"))

            logger.info(
                f"Rate limited for {title}. "
                f"Waiting {retry_after}s")

            await asyncio.sleep(
                retry_after)

            return await fetch_text(
                session,
                title)


        if r.status != 200:
            logger.info(
                f"{title} -> {r.status}")

            return None
        
        data = await r.json()
        pages = data["query"]["pages"]

        if not pages:
            return None

        extract = pages[0].get("extract")
        if not extract:
            logger.info(
                f"No extract returned: {title}")
            return None

        return extract

async def collect_text(df):
    connector = aiohttp.TCPConnector(limit=1)

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector) as session:

        texts = []

        for i, title in enumerate(
            df["title"],
            start=1):

            text = await fetch_text(
                session,
                title)

            texts.append(text)
            if i % 100 == 0:

                logger.info(
                    f"Downloaded "
                    f"{i:,}/{len(df):,}")

            await asyncio.sleep(0.1)
        
        successful = sum(
            text is not None
            and len(str(text).strip()) > 0
            for text in texts)

        failed = len(texts) - successful

        logger.info(
            f"Downloaded text for "
            f"{successful:,} of {len(texts):,} articles"
        )

        logger.info(
            f"Failed downloads: "
            f"{failed:,}"
        )

    df["article_text"] = texts

    df["word_count"] = (
        df["article_text"]
        .fillna("")
        .str.split()
        .str.len())

    return df

