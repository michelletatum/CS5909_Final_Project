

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

        if r.status == 429:

            retry_after = int(
                r.headers.get(
                    "Retry-After",
                    "10"
                )
            )

            print(
                f"Rate limited for {title}. "
                f"Waiting {retry_after}s"
            )

            await asyncio.sleep(
                retry_after
            )

            return await fetch_text(
                session,
                title
            )


        if r.status != 200:

            print(
                f"{title} -> {r.status}"
            )

            return None
        
        data = await r.json()

        pages = data["query"]["pages"]

        if not pages:
            return None

        extract = pages[0].get("extract")

        if not extract:

            print(
                f"No extract returned: {title}"
            )

            return None

        return extract

async def collect_text(df):


    
    connector = aiohttp.TCPConnector(
        limit=1
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector
    ) as session:

        texts = []

        for i, title in enumerate(
            df["title"],
            start=1
        ):

            text = await fetch_text(
                session,
                title
            )

            texts.append(text)

            if i % 100 == 0:

                print(
                    f"Downloaded "
                    f"{i:,}/{len(df):,}"
                )

            await asyncio.sleep(0.1)
        
        successful = sum(
            text is not None
            and len(str(text).strip()) > 0
            for text in texts
        )

        failed = len(texts) - successful

        print(
            f"Downloaded text for "
            f"{successful:,} of {len(texts):,} articles"
        )

        print(
            f"Failed downloads: "
            f"{failed:,}"
        )

    df["article_text"] = texts

#     print(
#     df["article_text"]
#     .isna()
#     .value_counts()
# )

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

