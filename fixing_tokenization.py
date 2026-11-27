import pandas as pd
import requests
import nltk
import time
from config import ACTION_API, HEADERS

from nltk.tokenize import word_tokenize
from nlp_processing import lexical_diversity

REQUEST_DELAY = 0.25

MAX_RETRIES = 10
BACKOFF_FACTOR = 2

def get_wikipedia_text(title):
    """
    Retrieve article text from Wikipedia with rate-limit handling.
    """

    url = "https://en.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "prop": "extracts",
        "titles": title,
        "explaintext": True,
        "format": "json",
        "redirects": 1,
    }

    # Normal pacing between requests
    time.sleep(REQUEST_DELAY)

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=30,
            )

            # Rate limited
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")

                if retry_after:
                    wait_time = int(retry_after)
                else:
                    wait_time = REQUEST_DELAY

                print(
                    f"Rate limited for '{title}'. "
                    f"Waiting {wait_time}s..."
                )

                time.sleep(wait_time)
                continue

            # Temporary Wikipedia/server issue
            if response.status_code in {
                500,
                502,
                503,
                504,
            }:
                wait_time = BACKOFF_FACTOR ** attempt

                print(
                    f"Server error {response.status_code} "
                    f"for '{title}'. "
                    f"Retrying in {wait_time}s..."
                )

                time.sleep(wait_time)
                continue

            response.raise_for_status()

            pages = response.json()["query"]["pages"]
            page = next(iter(pages.values()))

            return page.get("extract", "")

        except requests.exceptions.RequestException as error:
            if attempt == MAX_RETRIES - 1:
                raise

            wait_time = BACKOFF_FACTOR ** attempt

            print(
                f"Request failed for '{title}': {error}. "
                f"Retrying in {wait_time}s..."
            )

            time.sleep(wait_time)

    raise RuntimeError(
        f"Failed to retrieve Wikipedia article '{title}' "
        f"after {MAX_RETRIES} attempts."
    )


def calculate_article_lexical_diversity(title):
    """
    Calculate lexical diversity using the first 1500 words
    of a Wikipedia article.
    """
    text = get_wikipedia_text(title)

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
        
    words = text.split()[:1500]

    if not words:
        return None

    first_1500_words = " ".join(words)

    return lexical_diversity(first_1500_words)


# Load CSV
df = pd.read_csv("data/processed/wikipedia_final_dataset.csv",encoding="utf-8")
# df = df.head(100)
# Replace with the column containing Wikipedia article names
ARTICLE_COLUMN = "title"

# Overwrite existing lexical_diversity column
from tqdm import tqdm

tqdm.pandas()

df["lexical_diversity"] = df[ARTICLE_COLUMN].progress_apply(
    calculate_article_lexical_diversity
)

# Save back to the same CSV
df.to_csv(
    "data/processed/"
    "wikipedia_analytics.csv",
    index=False,
    encoding="utf-8-sig")

print("Updated lexical_diversity column.")