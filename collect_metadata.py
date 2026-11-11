import aiohttp
import pandas as pd
import aiohttp
import asyncio
import pandas as pd
from datetime import datetime, timezone
from config import HEADERS

# uses action API to pull metadata and contributors

ACTION_API = (
    "https://en.wikipedia.org/w/api.php"
)


async def get_unique_contributors(
    session,
    pageid
):

    params = {
        "action": "query",
        "pageids": pageid,
        "prop": "revisions",
        "rvprop": "user",
        "rvlimit": "max",
        "format": "json"
    }

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS
    ) as r:

        if r.status != 200:

            print(
                f"Error {r.status} "
                f"for page {pageid}"
            )

            return None

        data = await r.json()

    page = next(
        iter(
            data["query"]["pages"].values()
        )
    )

    revisions = page.get(
        "revisions",
        []
    )

    contributors = {
        rev.get("user")
        for rev in revisions
        if rev.get("user")
    }

    return len(contributors)

async def get_metadata(
    session,
    pageid
):

    params = {
        "action": "query",
        "pageids": pageid,
        "prop": (
            "info|coordinates|revisions"
        ),
        "inprop": "url",
        "rvlimit": "max",
        "rvprop": "timestamp|user",
        "format": "json"
    }

    async with session.get(
        ACTION_API,
        params=params,
        headers=HEADERS
    ) as r:

        if r.status == 429:

            retry_after = r.headers.get(
                "Retry-After",
                "10"
            )

            wait_time = int(retry_after)

            print(
                f"Rate limited. Sleeping {wait_time}s"
            )

            await asyncio.sleep(wait_time)

            return await get_metadata(
                session,
                pageid
            )

        if r.status != 200:

            print(
                f"Metadata error {r.status}"
            )

            return {
                "article_url": None,
                "article_age_days": None,
                "unique_contributors": None,
                "latitude": None,
                "longitude": None
            }

        data = await r.json()

        page = next(
            iter(
                data["query"]["pages"].values()
            )
        )

        revs = page.get("revisions", [])
        article_age_days = None
        if revs:

            timestamps = [
                r["timestamp"]
                for r in revs
                if "timestamp" in r
            ]

            if timestamps:

                oldest = min(timestamps)

                created = datetime.fromisoformat(
                    oldest.replace("Z", "+00:00")
                )

                article_age_days = (
                    datetime.now(timezone.utc)
                    - created
                ).days
                
        unique_contributors = (
        await get_unique_contributors(
            session,
            pageid
        )
)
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

            # "total_revisions":
            #     len(revs),

            "unique_contributors":
                unique_contributors,

            "latitude":
                latitude,

            "longitude":
                longitude,
                
            "article_age_days":
                article_age_days
        }       

async def collect_metadata(df):

    connector = aiohttp.TCPConnector(
        limit=1
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector
    ) as session:

        metadata = []

        for i, pageid in enumerate(
            df["article_id"],
            start=1
        ):

            item = await get_metadata(
                session,
                pageid
            )

            metadata.append(item)

        print(
            f"Metadata progress: "
            f"{i}/{len(df)}"
        )
        
        await asyncio.sleep(1)

    metadata_df = pd.DataFrame(
        metadata
    )

    return pd.concat(
        [
            df.reset_index(drop=True),
            metadata_df.reset_index(drop=True)
        ],
        axis=1
    )