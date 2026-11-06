import aiohttp
import asyncio
from config import HEADERS

async def get_total_views(
    session,
    title
):
    title = title.replace(" ", "_")

    url = (
      "https://wikimedia.org/api/rest_v1/"
      "metrics/pageviews/per-article/"
      f"en.wikipedia/all-access/user/"
      f"{title}/monthly/"
      "20150701/20251231"
    )

    try:

        async with session.get(url) as r:

            data = await r.json()

            return sum(
                x["views"]
                for x in data["items"]
            )

    except:

        return None
    
async def collect_pageviews(df):

    connector = aiohttp.TCPConnector(
        limit=2
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector
    ) as session:

        tasks = [
            get_total_views(
                session,
                title
            )
            for title in df["title"]
        ]

        views = await asyncio.gather(
            *tasks
        )

    df["total_views_2015_2025"] = views

    return df
