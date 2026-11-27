# import aiohttp
# import pandas as pd
# import aiohttp
# import asyncio
# import pandas as pd
# from datetime import datetime, timezone
# from config import HEADERS, ACTION_API
# import logging
# logger = logging.getLogger(__name__)

# async def get_unique_contributors(session,pageid):
#     """
#     Collect unique contributor data for given article
#     using passed API session. 
    
#     Args:
#         session (API session): Action API session
#         pageid (int): unique article ID

#     Returns:
#         int: value (int) of unique contributors for article
#     """

#     params = {
#         "action": "query",
#         "pageids": pageid,
#         "prop": "revisions",
#         "rvprop": "user",
#         "rvlimit": "max",
#         "format": "json"}

#     async with session.get(
#         ACTION_API,
#         params=params,
#         headers=HEADERS) as r:

#         if r.status != 200:
#             logger.info(f"Error {r.status} "f"for page {pageid}")

#             return None
#         data = await r.json()

#     page = next(iter(data["query"]["pages"].values()))
#     revisions = page.get("revisions",[])

#     contributors = {
#         rev.get("user")
#         for rev in revisions
#         if rev.get("user")}

#     return len(contributors)

# async def get_metadata(session,pageid):
#     """
#     Given session and pageid, collect metadata:
#     url, age, contributors, lat/long.
#     Sleep if rate limited, retry. Return none if data 
#     not accessible. 

#     Args:
#         session (Action API): API session
#         pageid (int): unique article ID

#     Returns:
#         dict: metadata for one article
#     """

#     params = {
#         "action": "query",
#         "pageids": pageid,
#         "prop": ("info|coordinates|revisions"),
#         "inprop": "url",
#         "rvlimit": "max",
#         "rvprop": "timestamp|user",
#         "format": "json"}

#     async with session.get(
#         ACTION_API,
#         params=params,
#         headers=HEADERS) as r:

#         # rate limited - 429, try again
#         if r.status == 429:

#             retry_after = r.headers.get(
#                 "Retry-After",
#                 "10")

#             wait_time = int(retry_after)
#             logger.info(f"Rate limited. Sleeping {wait_time}s")
#             await asyncio.sleep(wait_time)
            
#             # try again
#             return await get_metadata(session,pageid)

#         # not successful, return none
#         if r.status != 200:
#             logger.info(f"Metadata error {r.status}")
#             return {
#                 "article_url": None,
#                 "article_age_days": None,
#                 "unique_contributors": None,
#                 "latitude": None,
#                 "longitude": None}

#         data = await r.json()
#         page = next(iter(data["query"]["pages"].values()))

#         revs = page.get("revisions", [])
#         article_age_days = None
#         if revs:
#             timestamps = [
#                 r["timestamp"]
#                 for r in revs
#                 if "timestamp" in r]

#             if timestamps:
#                 oldest = min(timestamps)
#                 created = datetime.fromisoformat(oldest.replace("Z", "+00:00"))

#                 article_age_days = (datetime.now(timezone.utc) - created).days
                
#         unique_contributors = (await get_unique_contributors(session,pageid))
#         coords = page.get("coordinates", [])

#         if coords:
#             latitude = coords[0].get("lat")
#             longitude = coords[0].get("lon")
#         else:
#             latitude = None
#             longitude = None

#         return {
#             "article_url":
#                 page.get("fullurl"),
#             "unique_contributors":
#                 unique_contributors,
#             "latitude":
#                 latitude,
#             "longitude":
#                 longitude,
#             "article_age_days":
#                 article_age_days}       

# async def collect_metadata(df):
#     """
#     Collects and stores metadata for articles
#     in the passed dataframe.
#     Args:
#         df (dataframe): articles for metadata collection

#     Returns:
#         dataframe: merged dataframe concat on article ID
#     """
#     connector = aiohttp.TCPConnector(limit=1)
#     async with aiohttp.ClientSession(
#         headers=HEADERS,
#         connector=connector) as session:

#         metadata = []
#         for i, pageid in enumerate(
#             df["article_id"],start=1):

#             item = await get_metadata(
#                 session,
#                 pageid)

#             metadata.append(item)

#         logger.info(f"Metadata progress: "f"{i}/{len(df)}")
#         await asyncio.sleep(1)

#     metadata_df = pd.DataFrame(metadata)

#     return pd.concat(
#         [df.reset_index(drop=True),metadata_df.reset_index(drop=True)],axis=1)