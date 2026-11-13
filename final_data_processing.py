import pandas as pd
import asyncio
from pathlib import Path
import time
from datetime import timedelta
from bertopic_modeling import (run_bertopic)


def elapsed(start_time):
    seconds = time.perf_counter() - start_time
    return str(timedelta(seconds=round(seconds)))


async def main():
    bert_start = time.perf_counter()
    
    
    # get topic text from 3 csv files and process. create combined parquet output
    # drop any rows with missing topic text

    sample = pd.read_csv("data/processed/wikipedia_analytics_1200.csv",encoding="utf-8")
    # print(sample.head())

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

    sample = run_bertopic(
        sample
    )
    
#     print(
#     f"BERTopic completed in "
#     f"{elapsed(start)}"
# )
    

    
    # def fix_mojibake(value):

    #     if not isinstance(value, str):
    #         return value

    #     suspicious_markers = (
    #         "Ã",
    #         "Â",
    #         "â€",
    #         "Å",
    #         "ð",
    #     )

    #     if not any(marker in value for marker in suspicious_markers):
    #         return value

    #     repairs = []

    #     # UTF‑8 interpreted as Latin‑1
    #     try:
    #         repairs.append(
    #             value.encode("latin1").decode("utf-8")
    #         )
    #     except Exception:
    #         pass

    #     # UTF‑8 interpreted as cp1252
    #     try:
    #         repairs.append(
    #             value.encode("cp1252").decode("utf-8")
    #         )
    #     except Exception:
    #         pass

    #     for repaired in repairs:

    #         if (
    #             repaired.count("Ã")
    #             + repaired.count("Â")
    #             + repaired.count("Å")
    #         ) < (
    #             value.count("Ã")
    #             + value.count("Â")
    #             + value.count("Å")
    #         ):
    #             return repaired

    #     return value

    # sample = sample.map(fix_mojibake)

 


    export_df = sample

#     export_df.to_parquet(
#       "data/processed/"
#       "wikipedia_analytics.parquet"
#     )
    

    export_df.to_csv(
      "data/processed/"
      "wikipedia_BERT.csv",
      index=False,
      encoding="utf-8-sig"
    )
    print(
    f"\nTOTAL BERT TIME: "
    f"{elapsed(bert_start)}"
)
    
if __name__ == "__main__":

    asyncio.run(main())
