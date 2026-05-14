import os
import json
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed")

def process_sentiment():
    print("Processing sentiment data...")
    dataset = load_dataset("glue", "sst2")
    
    def format_split(split_name):
        data = dataset[split_name]
        formatted = [{"text": row["sentence"], "label": row["label"]} for row in data]
        with open(os.path.join(DATA_DIR, f"sentiment_{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump(formatted, f, ensure_ascii=False)
            
    format_split("train")
    format_split("validation")

def process_ner():
    print("Processing NER data...")
    dataset = load_dataset("conll2003")
    
    def format_split(split_name):
        data = dataset[split_name]
        formatted = [{"tokens": row["tokens"], "tags": row["ner_tags"]} for row in data]
        with open(os.path.join(DATA_DIR, f"ner_{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump(formatted, f, ensure_ascii=False)
            
    format_split("train")
    format_split("validation")

def process_qa():
    print("Processing QA data...")
    dataset = load_dataset("squad")
    
    def format_split(split_name):
        data = dataset[split_name]
        formatted = [{"context": row["context"], "question": row["question"], "answers": row["answers"]} for row in data]
        with open(os.path.join(DATA_DIR, f"qa_{split_name}.json"), "w", encoding="utf-8") as f:
            json.dump(formatted, f, ensure_ascii=False)
            
    format_split("train")
    format_split("validation")

if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    process_sentiment()
    process_ner()
    process_qa()
    print("Preprocessing complete.")
