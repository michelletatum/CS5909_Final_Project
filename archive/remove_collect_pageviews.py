# import aiohttp
# import asyncio
# from config import HEADERS
# from urllib.parse import quote

# async def get_total_views(session,title):
#     """
#     Use REST API to access total views for given
#     article between 2015 and 2025. 

#     Args:
#         session (REST API): REST API session
#         title (str): article title string

#     Returns:
#         int: total views for given article in listed timeframe
#     """
#     encoded_title = quote(title.replace(" ", "_"),safe="")
#     url = (
#         "https://wikimedia.org/api/rest_v1/"
#         "metrics/pageviews/per-article/"
#         f"en.wikipedia/all-access/user/"
#         f"{encoded_title}/monthly/"
#         "20150701/20251231")

#     try:
#         async with session.get(url, headers=HEADERS) as r:
#             if r.status == 429:
#                 retry_after = int(
#                     r.headers.get(
#                         "Retry-After",
#                         "10"
#                         ))
#                 await asyncio.sleep(
#                     retry_after)

#                 return await get_total_views(
#                     session,
#                     title)

#             if r.status != 200:
#                 return None

#             data = await r.json()

#             if "items" not in data:
#                 return None

#             return sum(item["views"] for item in data["items"])

#     except Exception as e:
#         return None
    
# async def collect_pageviews(df):
#     """
#     Using REST API, collect pageviews for articles in given
#     dataframe. Append to dataframe as total views between 2015
#     and 2025. 

#     Args:
#         df (dataframe): article set dataframe

#     Returns:
#         dataframe: dataframe with pageview data appended
#     """

#     connector = aiohttp.TCPConnector(limit=1)
#     async with aiohttp.ClientSession(
#         headers=HEADERS,
#         connector=connector) as session:
#         views = []

#         for i, title in enumerate(
#             df["title"],
#             start=1):

#             view_count = await get_total_views(
#                 session,
#                 title)
#             views.append(view_count)
#             await asyncio.sleep(0.1)

#     df = df.copy()
#     df["total_views_2015_2025"] = views

#     return df