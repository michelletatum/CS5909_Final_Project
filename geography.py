from geopy.geocoders import Nominatim
import pycountry_convert as pc


geolocator = Nominatim(
    user_agent="cs5909_wikipedia_project"
)

def get_location_info(
    latitude,
    longitude
):

    if latitude is None or longitude is None:

        return {
            "country": None,
            "state": None,
            "county": None,
            "city": None
        }

    try:

        location = geolocator.reverse(
            (latitude, longitude),
            language="en"
        )

        address = location.raw.get(
            "address",
            {}
        )

        return {

            "country":
                address.get("country"),

            "state":
                address.get(
                    "state"
                ),

            "county":
                address.get(
                    "county"
                ),

            "city":
                (
                    address.get("city")
                    or address.get("town")
                    or address.get(
                        "village"
                    )
                )
        }

    except:

        return {
            "country": None,
            "state": None,
            "county": None,
            "city": None
        }
        



def country_to_continent(
    country_name
):

    try:

        code = pc.country_name_to_country_alpha2(
            country_name
        )

        continent_code = (
            pc.country_alpha2_to_continent_code(
                code
            )
        )

        mapping = {
            "AF": "Africa",
            "AS": "Asia",
            "EU": "Europe",
            "NA": "North America",
            "OC": "Oceania",
            "SA": "South America",
            "AN": "Antarctica"
        }

        return mapping.get(
            continent_code
        )

    except:

        return None