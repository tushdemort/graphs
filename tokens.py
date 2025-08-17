import os
import glob
import json
import spacy
import csv
from tqdm import tqdm

nlp = spacy.load("en_core_web_sm")
# doc = nlp(description)

def get_paths(folder_name:str)->list[str]:
    json_files = glob.glob(os.path.join(folder_name, "**", "*.json"), recursive=True)
    return json_files


def load_json(file_paths:list[str])->dict[str,str]:
    text={}
    for file in file_paths:
        file_root = file.split('/')[-1].split('.')[0]
        with open(file,'r',encoding='utf-8') as f:
            text[file_root] = json.load(f)['response'].split('\n')[0].split("Description:")[-1].strip()
    return text

def get_token(text_maps):
    text_token={}
    for i in tqdm(text_maps.keys(),desc="Processing Keywords"):
        doc=nlp(text_maps[i])
        geo_keywords = []
        for token in doc:
            if token.pos_ in {"NOUN", "ADJ"} and not token.is_stop:
                geo_keywords.append(token.lemma_)
        text_token[i] = geo_keywords
    with open("output.json","w",encoding="utf-8") as f:
        json.dump(text_token,f,indent=4)

if __name__ == "__main__":
    paths = get_paths('desc')
    text_maps = load_json(paths)
    get_token(text_maps)

