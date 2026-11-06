import aiohttp
import pandas as pd
import aiohttp
import asyncio
import pandas as pd
from datetime import datetime, timezone
from config import HEADERS

ACTION_API = (
    "https://en.wikipedia.org/w/api.php"
)


async def get_unique_contributors(
    session,
    pageid
):

    contributors = set()

    rvcontinue = None

    MAX_BATCHES = 50
    batch_count =0
    while True:

        batch_count += 1
        
        if batch_count > MAX_BATCHES:

            print(
                f"Reached revision cap for {pageid}"
            )

            break
        
        params = {
            "action": "query",
            "pageids": pageid,
            "prop": "revisions",
            "rvprop": "user",
            "rvlimit": "max",
            "format": "json"
        }

        if rvcontinue:
            params["rvcontinue"] = rvcontinue

        async with session.get(
            ACTION_API,
            params=params,
            headers=HEADERS
        ) as r:

            if r.status == 429:

                wait_time = int(
                    r.headers.get(
                        "Retry-After",
                        "10"
                    )
                )

                print(
                    f"Rate limited on {pageid}, "
                    f"waiting {wait_time}s"
                )

                await asyncio.sleep(
                    wait_time
                )

                continue

            if r.status != 200:

                print(
                    f"Error {r.status} "
                    f"for page {pageid}"
                )

                break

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

        for rev in revisions:

            user = rev.get("user")

            if user:

                contributors.add(user)

        if "continue" not in data:

            break

        rvcontinue = (
            data["continue"]
            ["rvcontinue"]
        )

        await asyncio.sleep(
            0.25
        )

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

        tasks = [
            get_metadata(
                session,
                pageid
            )
            for pageid in df["article_id"]
        ]

        metadata = await asyncio.gather(
            *tasks
        )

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