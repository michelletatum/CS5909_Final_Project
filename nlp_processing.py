import spacy
import textstat
import pandas as pd

nlp = spacy.load(
    "en_core_web_trf"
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
    
    
def extract_entities(text):

    doc = nlp(text)

    persons = []
    orgs = []
    locs = []
    products = []
    events = []

    for ent in doc.ents:

        if ent.label_ == "PERSON":
            persons.append(ent.text)

        elif ent.label_ == "ORG":
            orgs.append(ent.text)

        elif ent.label_ in [
            "GPE",
            "LOC"
        ]:
            locs.append(ent.text)

        elif ent.label_ == "PRODUCT":
            products.append(ent.text)

        elif ent.label_ == "EVENT":
            events.append(ent.text)

    return {

        "persons":
            list(set(persons)),

        "organizations":
            list(set(orgs)),

        "locations":
            list(set(locs)),

        "products":
            list(set(products)),

        "events":
            list(set(events))
    }
    
def lexical_diversity(text):

    tokens = text.lower().split()

    return len(set(tokens)) / len(tokens)