import spacy
import textstat
import pandas as pd
from nltk.tokenize import word_tokenize
import nltk



nlp = spacy.load(
    "en_core_web_md"
)

def readability(text):
    """_summary_

    Args:
        text (_type_): _description_

    Returns:
        _type_: _description_
    """
    return {
        "flesch":
            textstat.flesch_reading_ease(
                text),
        "smog":
            textstat.smog_index(
                text)}
    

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
    """
    Calculate lexical diversity (type-token ratio).

    Args:
        text (str): Input text.

    Returns:
        float: Ratio of unique tokens to total tokens.
    """
    tokens = [
        token
        for token in word_tokenize(text.lower())
        if token.isalnum()]

    if not tokens:
        return 0.0

    return len(set(tokens)) / len(tokens)
