import pandas as pd
import asyncio
from pathlib import Path
import time
from datetime import timedelta
from bertopic_modeling import (run_bertopic)
import numpy as np

# run once
# manually label topic_review.csv
# run again
def elapsed(start_time):
    seconds = time.perf_counter() - start_time
    return str(timedelta(seconds=round(seconds)))

async def main():
    bert_start = time.perf_counter()
    # get topic text from 3 csv files and process. create combined parquet output
    # drop any rows with missing topic text
    sample = pd.read_csv("data/processed/wikipedia_analytics_15k.csv",encoding="utf-8")

    documents = (
        sample["topic_text"]
        .fillna("")
        .astype(str)
        .tolist())

    documents = [
        d.strip()
        for d in documents
        if d.strip()]

    print(f"Documents for BERTopic: "f"{len(documents)}")

    sample = run_bertopic(sample)
    sample.to_csv(
      "data/processed/"
      "wikipedia_BERT.csv",
      index=False,
      encoding="utf-8-sig")
    print(
    f"\nTOTAL BERT TIME: "
    f"{elapsed(bert_start)}")
    
    # save data
    sample.to_parquet("wikipedia_final_dataset_umap.parquet",index=False)
    
if __name__ == "__main__":
    asyncio.run(main())
