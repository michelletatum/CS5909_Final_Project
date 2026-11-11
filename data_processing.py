
import asyncio
import pandas as pd
from pathlib import Path
import time
from datetime import timedelta

from collect_articles import (collect_candidates, stratify_estimated, stratify_actual)

from collect_pageviews import collect_pageviews

from collect_text import (collect_text,stratify)

# from config import stratify_actual, stratify_estimated
from nlp_processing import (readability,extract_entities, lexical_diversity)

from collect_metadata import (collect_metadata)

from geography import(get_location_info, country_to_continent)

from bertopic_modeling import (run_bertopic)

async def main():
    # metadata collection
    start = time.perf_counter()
    
    
    # get topic text from csv file and process each as 1 document
    # drop any rows with missing topic text

    documents = (
        sample["topic_text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    documents = [
        d.strip()
        for d in documents
        if d.strip()
    ]

    print(
        f"Documents for BERTopic: "
        f"{len(documents)}"
    )

    start = time.perf_counter()

    sample = run_bertopic(
        sample
    )
    
    print(
    f"BERTopic completed in "
    f"{elapsed(start)}"
)
    
    # TODO move this somewhere else 
    
    def fix_mojibake(value):

        if not isinstance(value, str):
            return value

        suspicious_markers = (
            "Ã",
            "Â",
            "â€",
            "Å",
            "ð",
        )

        if not any(marker in value for marker in suspicious_markers):
            return value

        repairs = []

        # UTF‑8 interpreted as Latin‑1
        try:
            repairs.append(
                value.encode("latin1").decode("utf-8")
            )
        except Exception:
            pass

        # UTF‑8 interpreted as cp1252
        try:
            repairs.append(
                value.encode("cp1252").decode("utf-8")
            )
        except Exception:
            pass

        for repaired in repairs:

            if (
                repaired.count("Ã")
                + repaired.count("Â")
                + repaired.count("Å")
            ) < (
                value.count("Ã")
                + value.count("Â")
                + value.count("Å")
            ):
                return repaired

        return value

    sample = sample.map(fix_mojibake)

    # for col in sample.columns:

    #     bad_rows = sample[
    #         sample[col]
    #         .astype(str)
    #         .str.contains(
    #             r"Ã|Â|Å",
    #             regex=True,
    #             na=False
    #         )
    #     ]

    #     # if len(bad_rows) > 0:
    #     #     print(
    #     #         f"Possible mojibake in {col}:"
    #     #     )
    #     #     print(
    #     #         bad_rows[col].head()
    #     #     )


    export_df = sample.drop(
        columns=[
            "article_text",
            "topic_text",
            "article_size",
            "estimated_words",
        ],
        errors="ignore"
    )

    export_df.to_parquet(
      "data/processed/"
      "wikipedia_analytics.parquet"
    )
    

    export_df.to_csv(
      "data/processed/"
      "wikipedia_analytics.csv",
      index=False,
      encoding="utf-8-sig"
    )
    print(
    f"\nTOTAL PIPELINE TIME: "
    f"{elapsed(pipeline_start)}"
)