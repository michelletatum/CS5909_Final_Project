import sqlite3
import logging
import pycountry_convert as pc
from pathlib import Path
from geopy.geocoders import Nominatim
from geopy.exc import (GeocoderTimedOut,GeocoderServiceError)
import pandas as pd
from geopy.extra.rate_limiter import RateLimiter

geolocator = Nominatim(user_agent="cs5909_wikipedia_project",timeout=10)

reverse = RateLimiter(geolocator.reverse,min_delay_seconds=2,swallow_exceptions=False)

logger = logging.getLogger(__name__)

CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = CACHE_DIR / "geocache.db"
CONTINENT_CACHE = {}
CACHE_HITS = 0
CACHE_MISSES = 0

def get_location_info(latitude, longitude):
    """
    Given latitude and longitude, generate
    country, state, county, city, if available.
    If data is cached, use cached data to avoid
    additional lookups on Nominatim. 

    Args:
        latitude (float): latitude
        longitude (float): longitude

    Returns:
        dict: dict with loc data
    """

    if (
        pd.isna(latitude)
        or
        pd.isna(longitude)):
        return {
            "country": None,
            "state": None,
            "county": None,
            "city": None}

    # Round coordinates
    latitude = round(latitude, 4)
    longitude = round(longitude, 4)

    cached = get_cached_location(
        latitude,
        longitude
    )
    if cached:
        return cached
    try:
        location = reverse(
            (latitude, longitude),
            language="en")

        if location is None:
            result = {
                "country": None,
                "state": None,
                "county": None,
                "city": None}

        else:
            address = location.raw.get(
                "address",{})
            result = {
                "country":
                    address.get("country"),

                "state":
                    address.get("state"),

                "county":
                    address.get("county"),

                "city":
                    address.get("city")
                    or address.get("town")
                    or address.get("village")}

        save_cached_location(
            latitude,
            longitude,
            result
        )

        return result

    except (
        GeocoderTimedOut,
        GeocoderServiceError,
        Exception
    ) as e:

        logger.warning(
            "Geocoding failed for "
            "(%s, %s): %s",
            latitude,
            longitude,
            e)

        return {
            "country": None,
            "state": None,
            "county": None,
            "city": None}

def country_to_continent(country_name):
    """
    Given country code, convert to continent

    Args:
        country_name (str): country name

    Returns:
        str: continent name of given country
    """
    
    if not country_name:
        return None

    if country_name in CONTINENT_CACHE:
        return CONTINENT_CACHE[country_name]

    try:
        code = (
            pc.country_name_to_country_alpha2(
                country_name))
        continent_code = (
            pc.country_alpha2_to_continent_code(
                code))
        mapping = {
            "AF": "Africa",
            "AS": "Asia",
            "EU": "Europe",
            "NA": "North America",
            "OC": "Oceania",
            "SA": "South America",
            "AN": "Antarctica"}

        result = mapping.get(
            continent_code)
        CONTINENT_CACHE[country_name] = result
        return result

    except Exception:
        CONTINENT_CACHE[country_name] = None
        return None
    
def initialize_cache():
    """
    initialize cache db sqlite3 for coord storage
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS geocache (
            latitude REAL,
            longitude REAL,
            country TEXT,
            state TEXT,
            county TEXT,
            city TEXT,
            PRIMARY KEY (
                latitude,
                longitude
            )
        )
    """)
    conn.commit()
    conn.close()

initialize_cache()

def get_cached_location(
    latitude,
    longitude):
    """check if data is cached to avoid multiple lookups"""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        """
        SELECT
            country,
            state,
            county,
            city
        FROM geocache
        WHERE latitude = ?
        AND longitude = ?
        """,
        (latitude, longitude))

    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "country": row[0],
            "state": row[1],
            "county": row[2],
            "city": row[3]}
    return None

def save_cached_location(
    latitude,
    longitude,
    location_data):
    """Save cached data to avoid many lookups"""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        INSERT OR REPLACE INTO geocache (
            latitude,
            longitude,
            country,
            state,
            county,
            city
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            latitude,
            longitude,
            location_data["country"],
            location_data["state"],
            location_data["county"],
            location_data["city"]))
    conn.commit()
    conn.close()