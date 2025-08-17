import spacy

nlp = spacy.load("en_core_web_sm")
# nlp = spacy.load("en_core_web_trf")
description = """
The CAD model appears to represent a mechanical component, likely a flange or a similar part used in industrial machinery or equipment.
The part features a central cylindrical boss with a flange-like structure around it, suggesting it might be used to attach or mount onto another component.
The symmetry and alignment across the views indicate it is designed to be symmetrical and robust, possibly used in a high-stress application such as a bearing housing or a similar part in a machine system.
"""
doc = nlp(description)

geo_keywords = []
for token in doc:
    if token.pos_ in {"NOUN", "ADJ"} and not token.is_stop:
        geo_keywords.append(token.lemma_)

print(list(set(geo_keywords)))