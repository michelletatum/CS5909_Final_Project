import aiohttp
import asyncio
import pandas as pd
import json
from config import ACTION_API, HEADERS
import json

async def get_random_pages(session):

    params = {
        "action": "query",
        "generator": "random",
        "grnnamespace": 0,
        "grnlimit": 50,
        "prop": "info",
        "format": "json",
        "formatversion": 2
    }

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS
    ) as r:

        if r.status != 200:
            print(
                f"Status: {r.status}"
            )
            return None

        return await r.json()


async def collect_candidates(limit=75000):

    pages = []

    headers = {
        "User-Agent":
        "CS5909-WikipediaResearch/1.0 "
        "(michelle.tatum@uvm.edu)"
    }

    async with aiohttp.ClientSession(
        headers=headers
    ) as session:

        while len(pages) < limit:

            data = await get_random_pages(
                session
            )

            if not data:
                continue

            if "query" not in data:
                continue

            query_pages = (
                data["query"]["pages"]
            )

            for p in query_pages:

                if "length" not in p:
                    continue

                pages.append({
                    "article_id":
                        p["pageid"],

                    "title":
                        p["title"],

                    "article_size":
                        p["length"]
                })

                if len(pages) >= limit:
                    break

            print(
                f"Collected "
                f"{len(pages)}/{limit}"
            )

            await asyncio.sleep(1)

    df = pd.DataFrame(pages)

    df["estimated_words"] = (
        df["article_size"] / 6
    ).astype(int)

    return df
