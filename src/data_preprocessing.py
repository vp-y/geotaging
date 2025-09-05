import jsonlines
import spacy
from datasets import Dataset

nlp = spacy.blank("en")

def convert_conll_to_jsonl(conll_path, jsonl_path):
    """
    Read a CoNLL-format file with tokens and BIO labels,
    output a JSON Lines file with fields: tokens, labels.
    """
    examples = []
    tokens, labels = [], []

    with open(conll_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    examples.append({"tokens": tokens, "labels": labels})
                    tokens, labels = [], []
            else:
                tok, label = line.split()
                tokens.append(tok)
                labels.append(label)
    if tokens:
        examples.append({"tokens": tokens, "labels": labels})

    with jsonlines.open(jsonl_path, mode="w") as writer:
        writer.write_all(examples)

    return jsonl_path

def load_dataset(jsonl_path):
    """
    Load processed JSONL into Hugging Face Dataset
    """
    ds = Dataset.from_json(jsonl_path)
    return ds

if __name__ == "__main__":
    convert_conll_to_jsonl("../data/raw/train.conll", "../data/processed/train.jsonl")
    convert_conll_to_jsonl("../data/raw/dev.conll",   "../data/processed/dev.jsonl")
