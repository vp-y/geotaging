import torch
from transformers import BertTokenizerFast
from model import build_model

def predict(texts, model_path="../models/bert-geotag"):
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-cased")
    model = build_model(num_labels=model.config.num_labels)
    model.load_state_dict(torch.load(f"{model_path}/pytorch_model.bin"))
    model.eval()

    inputs = tokenizer(texts, is_split_into_words=False, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = model(**inputs).logits
    predictions = outputs.argmax(-1)
    tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
    labels = [model.config.id2label[p.item()] for p in predictions[0]]
    return list(zip(tokens, labels))

if __name__ == "__main__":
    sample = "The University of Auckland is located in Auckland, New Zealand."
    print(predict(sample))
