# pip install -r requirements.txt
# python -m spacy download en_core_web_md
ACTION_API = "https://en.wikipedia.org/w/api.php"

REST_BASE = (
 "https://en.wikipedia.org/api/rest_v1"
)

PAGEVIEWS_BASE = (
    "https://wikimedia.org/api/rest_v1"
)

# Constants for article collection and stratification
SHORT_MIN = 300
SHORT_MAX = 1500
MEDIUM_MIN = 1500
MEDIUM_MAX = 5000
LONG_MIN = 5000
# Threshold for long articles based on size (in bytes)
LONG_SIZE_THRESHOLD = 60000

# article targets for each category. increase these values to scale up
SHORT_TARGET = 3000
MEDIUM_TARGET = 4000
LONG_TARGET = 3000
TOTAL_TARGET = 10000
CANDIDATE_LIMIT = 30000
# CANDIDATE_RETRY_LIMIT = 300
# LONG_PRECISION_ESTIMATE = 0.33
# oversampling factors for each category
OVERSAMPLE_FACTOR = 3
OVERSAMPLE_FACTOR_LONG = 10

# Date range for article collection
START_DATE = "20150701"
END_DATE = "20251231"

# Batch size for API requests
BATCH_SIZE = 300

MAX_CONNECTIONS = 20

# headers for API requests
HEADERS = {
    "User-Agent": (
        "CS5909-WikipediaResearch/1.0 "
        "(michelle.tatum@uvm.edu)"
    )
}


