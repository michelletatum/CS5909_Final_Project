import aiohttp
import asyncio
from config import HEADERS

#from collect_pageviews import get_total_views

from urllib.parse import quote

async def get_total_views(
    session,
    title
):

    encoded_title = quote(
        title.replace(" ", "_"),
        safe=""
    )

    url = (
        "https://wikimedia.org/api/rest_v1/"
        "metrics/pageviews/per-article/"
        f"en.wikipedia/all-access/user/"
        f"{encoded_title}/monthly/"
        "20150701/20251231"
    )

    try:

        async with session.get(url, headers=HEADERS) as r:

            if r.status == 429:

                retry_after = int(
                    r.headers.get(
                        "Retry-After",
                        "10"
                    )
                )

                # print(
                #     f"Rate limited pageviews: "
                #     f"{title}"
                # )

                await asyncio.sleep(
                    retry_after
                )

                return await get_total_views(
                    session,
                    title
                )

            if r.status != 200:

                # print(
                #     f"{title} "
                #     f"pageviews -> "
                #     f"{r.status}"
                # )

                return None

            data = await r.json()

            if "items" not in data:

                # print(
                #     f"No pageview data: "
                #     f"{title}"
                # )

                return None

            return sum(
                item["views"]
                for item in data["items"]
            )

    except Exception as e:

        # print(
        #     f"Pageviews error "
        #     f"for {title}: {e}"
        # )

        return None
    




async def collect_pageviews(df):

    connector = aiohttp.TCPConnector(
        limit=1
    )

    async with aiohttp.ClientSession(
        headers=HEADERS,
        connector=connector
    ) as session:

        views = []

        total_articles = len(df)

        for i, title in enumerate(
            df["title"],
            start=1
        ):

            view_count = await get_total_views(
                session,
                title
            )

            views.append(
                view_count
            )

            # if i % 100 == 0:

            #     print(
            #         f"Pageviews "
            #         f"{i:,}/{total_articles:,}"
            #     )

            await asyncio.sleep(0.1)

    df = df.copy()

    df["total_views_2015_2025"] = views

    # print(
    #     "Pageviews present:",
    #     df["total_views_2015_2025"]
    #     .notna()
    #     .sum()
    # )

    # print(
    #     "Pageviews missing:",
    #     df["total_views_2015_2025"]
    #     .isna()
    #     .sum()
    # )

    return df