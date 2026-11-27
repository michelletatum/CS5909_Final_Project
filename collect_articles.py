import aiohttp
import asyncio
import pandas as pd
import logging
from config import (ACTION_API, CANDIDATE_LIMIT, 
                    HEADERS, REST_BASE, OVERSAMPLE_FACTOR_LONG, 
                    SHORT_MIN, SHORT_MAX, MEDIUM_MIN, MEDIUM_MAX, 
                    LONG_MIN, SHORT_TARGET, MEDIUM_TARGET, 
                    LONG_TARGET, LONG_SIZE_THRESHOLD)

from urllib.parse import quote
from datetime import datetime, timezone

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

async def get_unique_contributors(session,pageid):
    """
    Collect unique contributor data for given article
    using passed API session. 
    
    Args:
        session (API session): Action API session
        pageid (int): unique article ID

    Returns:
        int: value (int) of unique contributors for article
    """

    params = {
        "action": "query",
        "pageids": pageid,
        "prop": "revisions",
        "rvprop": "user",
        "rvlimit": "max",
        "format": "json"}

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS) as r:

        if r.status != 200:
            logger.info(f"Error {r.status} "f"for page {pageid}")

            return None
        data = await r.json()

    page = next(iter(data["query"]["pages"].values()))
    revisions = page.get("revisions",[])

    contributors = {
        rev.get("user")
        for rev in revisions
        if rev.get("user")}

    return len(contributors)

async def get_metadata(session,pageid):
    """
    Given session and pageid, collect metadata:
    url, age, contributors, lat/long.
    Sleep if rate limited, retry. Return none if data 
    not accessible. 

    Args:
        session (Action API): API session
        pageid (int): unique article ID

    Returns:
        dict: metadata for one article
    """

    params = {
        "action": "query",
        "pageids": pageid,
        "prop": ("info|coordinates|revisions"),
        "inprop": "url",
        "rvlimit": "max",
        "rvprop": "timestamp|user",
        "format": "json"}

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS) as r:

        # rate limited - 429, try again
        if r.status == 429:

            retry_after = r.headers.get(
                "Retry-After",
                "10")

            wait_time = int(retry_after)
            logger.info(f"Rate limited. Sleeping {wait_time}s")
            await asyncio.sleep(wait_time)
            
            # try again
            return await get_metadata(session,pageid)

        # not successful, return none
        if r.status != 200:
            logger.info(f"Metadata error {r.status}")
            return {
                "article_url": None,
                "article_age_days": None,
                "unique_contributors": None,
                "latitude": None,
                "longitude": None}

        data = await r.json()
        page = next(iter(data["query"]["pages"].values()))

        revs = page.get("revisions", [])
        article_age_days = None
        if revs:
            timestamps = [
                r["timestamp"]
                for r in revs
                if "timestamp" in r]

            if timestamps:
                oldest = min(timestamps)
                created = datetime.fromisoformat(oldest.replace("Z", "+00:00"))

                article_age_days = (datetime.now(timezone.utc) - created).days
                
        unique_contributors = (await get_unique_contributors(session,pageid))
        coords = page.get("coordinates", [])

        if coords:
            latitude = coords[0].get("lat")
            longitude = coords[0].get("lon")
        else:
            latitude = None
            longitude = None

        return {
            "article_url":
                page.get("fullurl"),
            "unique_contributors":
                unique_contributors,
            "latitude":
                latitude,
            "longitude":
                longitude,
            "article_age_days":
                article_age_days}       

async def collect_metadata(df):
    """
    Collects and stores metadata for articles
    in the passed dataframe.
    Args:
        df (dataframe): articles for metadata collection

    Returns:
        dataframe: merged dataframe concat on article ID
    """
    connector = aiohttp.TCPConnector(limit=1)
    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector) as session:

        metadata = []
        for i, pageid in enumerate(
            df["article_id"],start=1):

            item = await get_metadata(
                session,
                pageid)

            metadata.append(item)

        logger.info(f"Metadata progress: "f"{i}/{len(df)}")
        await asyncio.sleep(1)

    metadata_df = pd.DataFrame(metadata)

    return pd.concat(
        [df.reset_index(drop=True),metadata_df.reset_index(drop=True)],axis=1)

async def get_total_views(session,title):
    """
    Use REST API to access total views for given
    article between 2015 and 2025. 

    Args:
        session (REST API): REST API session
        title (str): article title string

    Returns:
        int: total views for given article in listed timeframe
    """
    encoded_title = quote(title.replace(" ", "_"),safe="")
    url = (
        "https://wikimedia.org/api/rest_v1/"
        "metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/"
        f"{encoded_title}/monthly/"
        "20150701/20251231")

    try:
        async with session.get(url, headers=HEADERS) as r:
            if r.status == 429:
                retry_after = int(
                    r.headers.get(
                        "Retry-After",
                        "10"
                        ))
                await asyncio.sleep(
                    retry_after)

                return await get_total_views(
                    session,
                    title)

            if r.status != 200:
                return None

            data = await r.json()

            if "items" not in data:
                return None

            return sum(item["views"] for item in data["items"])

    except Exception as e:
        return None
    
async def collect_pageviews(df):
    """
    Using REST API, collect pageviews for articles in given
    dataframe. Append to dataframe as total views between 2015
    and 2025. 

    Args:
        df (dataframe): article set dataframe

    Returns:
        dataframe: dataframe with pageview data appended
    """

    connector = aiohttp.TCPConnector(limit=1)
    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector) as session:
        views = []

        for i, title in enumerate(
            df["title"],
            start=1):

            view_count = await get_total_views(
                session,
                title)
            views.append(view_count)
            await asyncio.sleep(0.1)

    df = df.copy()
    df["total_views_2015_2025"] = views

    return df