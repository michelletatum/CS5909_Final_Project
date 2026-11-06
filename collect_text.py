

import aiohttp
import asyncio
import pandas as pd
import numpy as np
from urllib.parse import quote
from tqdm import tqdm

from config import ACTION_API

REST_BASE = (
 "https://en.wikipedia.org/api/rest_v1"
)

HEADERS = {
    "User-Agent": (
        "CS5909-WikipediaResearch/1.0 "
        "(michelle.tatum@uvm.edu)"
    )
}


async def fetch_text(session, title):

    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "titles": title,
        "format": "json",
        "formatversion": 2
    }

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS
    ) as r:

        if r.status != 200:
            return None

        data = await r.json()

        pages = data["query"]["pages"]

        if not pages:
            return None

        return pages[0].get("extract")

async def collect_text(df):


    
    connector = aiohttp.TCPConnector(
        limit=1
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector
    ) as session:

        tasks = [
            fetch_text(session, t)
            for t in df["title"]
        ]

        texts = await asyncio.gather(
            *tasks
        )

    df["article_text"] = texts

    df["word_count"] = (
        df["article_text"]
        .fillna("")
        .str.split()
        .str.len()
    )

    return df

def stratify(df):

    short_df = df[
        (df.word_count >= 300)
        &
        (df.word_count < 1500)
    ]

    medium_df = df[
        (df.word_count >= 1500)
        &
        (df.word_count < 5000)
    ]

    long_df = df[
        df.word_count >= 5000
    ]

    sample = pd.concat([
        short_df.sample(
            3000,
            random_state=42
        ),
        medium_df.sample(
            4000,
            random_state=42
        ),
        long_df.sample(
            3000,
            random_state=42
        )
    ])

    return sample

