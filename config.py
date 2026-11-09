# pip install -r requirements.txt
# python -m spacy download en_core_web_trf

import pandas as pd

ACTION_API = "https://en.wikipedia.org/w/api.php"

REST_API = "https://en.wikipedia.org/api/rest_v1"

PAGEVIEWS_BASE = (
    "https://wikimedia.org/api/rest_v1"
)

SHORT_MIN = 300
SHORT_MAX = 1500

MEDIUM_MIN = 1500
MEDIUM_MAX = 5000

LONG_MIN = 5000

SHORT_TARGET = 3000
MEDIUM_TARGET = 4000
LONG_TARGET = 3000

TOTAL_TARGET = 10000

START_DATE = "20150701"
END_DATE = "20251231"

BATCH_SIZE = 100

MAX_CONNECTIONS = 20

HEADERS = {
    "User-Agent": (
        "CS5909-WikipediaResearch/1.0 "
        "(michelle.tatum@uvm.edu)"
    )
}

def stratify_estimated(
    df,
    short_target=4000,
    medium_target=5000,
    long_target=5000,
    random_state=42
):
    """
    Stratify Wikipedia articles using article_size (bytes)
    as a proxy for word count.

    Assumption:
        estimated_words = article_size / 6

    Returns:
        DataFrame containing:
            3000 short articles
            4000 medium articles
            3000 long articles
    """

    # Estimate word counts from article size
    df = df.copy()

    df["estimated_words"] = (
        df["article_size"] / 6
    ).astype(int)

    # Short articles
    short_df = df[
        (df["estimated_words"] >= SHORT_MIN)
        &
        (df["estimated_words"] < SHORT_MAX)
    ]

    # Medium articles
    medium_df = df[
        (df["estimated_words"] >= MEDIUM_MIN)
        &
        (df["estimated_words"] < MEDIUM_MAX)
    ]

    # Long articles
    long_df = df[
        df["estimated_words"] >= LONG_MIN
    ]

    # print(f"Short articles available: {len(short_df):,}")
    # print(f"Medium articles available: {len(medium_df):,}")
    # print(f"Long articles available: {len(long_df):,}")

    # Safety checks
    # if len(short_df) < SHORT_TARGET:
    #     raise ValueError(
    #         f"Not enough short articles. "
    #         f"Found {len(short_df)}, "
    #         f"need {SHORT_TARGET}"
    #     )

    # if len(medium_df) < MEDIUM_TARGET:
    #     raise ValueError(
    #         f"Not enough medium articles. "
    #         f"Found {len(medium_df)}, "
    #         f"need {MEDIUM_TARGET}"
    #     )

    # if len(long_df) < LONG_TARGET:
    #     raise ValueError(
    #         f"Not enough long articles. "
    #         f"Found {len(long_df)}, "
    #         f"need {LONG_TARGET}"
    #     )

    # Sample from each bucket
    short_n = min(short_target, len(short_df))
    medium_n = min(medium_target, len(medium_df))
    long_n = min(long_target, len(long_df))


    # print(f"Sampling {short_n} short articles")
    # print(f"Sampling {medium_n} medium articles")
    # print(f"Sampling {long_n} long articles")

    short_sample = short_df.sample(
        n=short_n,
        random_state=random_state
    )

    medium_sample = medium_df.sample(
        n=medium_n,
        random_state=random_state
    )

# Handle case where there are no long articles
    if long_n > 0:
        long_sample = long_df.sample(
            n=long_n,
            random_state=random_state
        )
    else:
        long_sample = pd.DataFrame(columns=df.columns)
        # Combine samples
        

    # Shuffle final dataset
    sample = pd.concat([
    short_sample,
    medium_sample,
    long_sample])
    
    sample = sample.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    print(
        f"Final sample size: {len(sample):,}"
    )

    return sample


import pandas as pd


def stratify_actual(
    df,
    short_target=3000,
    medium_target=4000,
    long_target=3000,
    random_state=42
):
    """
    Final stratification using actual word counts.
    """

    short_df = df[
        (df["word_count"] >= SHORT_MIN)
        &
        (df["word_count"] < SHORT_MAX)
    ]

    medium_df = df[
        (df["word_count"] >= MEDIUM_MIN)
        &
        (df["word_count"] < MEDIUM_MAX)
    ]

    long_df = df[
        df["word_count"] >= LONG_MIN
    ]

    # print(
    #     f"Actual short articles: {len(short_df)}"
    # )

    # print(
    #     f"Actual medium articles: {len(medium_df)}"
    # )

    # print(
    #     f"Actual long articles: {len(long_df)}"
    # )

    short_n = min(
        short_target,
        len(short_df)
    )

    medium_n = min(
        medium_target,
        len(medium_df)
    )

    long_n = min(
        long_target,
        len(long_df)
    )

    short_sample = short_df.sample(
        n=short_n,
        random_state=random_state
    )

    medium_sample = medium_df.sample(
        n=medium_n,
        random_state=random_state
    )

    long_sample = long_df.sample(
        n=long_n,
        random_state=random_state
    )

    final_df = pd.concat([
        short_sample,
        medium_sample,
        long_sample
    ])

    final_df = final_df.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    print(
        f"Final sample size: {len(final_df)}"
    )

    return final_df