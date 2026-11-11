import spacy
import textstat
import pandas as pd

nlp = spacy.load(
    "en_core_web_md"
)

def readability(text):

    return {
        "flesch":
            textstat.flesch_reading_ease(
                text
            ),

        "smog":
            textstat.smog_index(
                text
            )
    }
    

def extract_entities_batch(texts):

    results = []

    for doc in nlp.pipe(
        texts,
        batch_size=16
    ):

        persons = set()
        orgs = set()
        locs = set()
        # products = set()
        events = set()

        for ent in doc.ents:

            if ent.label_ == "PERSON":
                persons.add(ent.text)

            elif ent.label_ == "ORG":
                orgs.add(ent.text)

            elif ent.label_ in [
                "GPE",
                "LOC"
            ]:
                locs.add(ent.text)

            # elif ent.label_ == "PRODUCT":
            #     products.add(ent.text)

            elif ent.label_ == "EVENT":
                events.add(ent.text)

        results.append({
            "persons": list(persons),
            "organizations": list(orgs),
            "locations": list(locs),
            # "products": list(products),
            "events": list(events)
        })

    return results

def lexical_diversity(text):

    tokens = text.lower().split()

    if not tokens:
        return 0

    return (
        len(set(tokens))
        / len(tokens)
    )
