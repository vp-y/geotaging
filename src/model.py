from transformers import BertForTokenClassification, BertConfig

def build_model(num_labels):
    """
    Initialize a BERT-based token classification model.
    """
    config = BertConfig.from_pretrained(
        "bert-base-cased",
        num_labels=num_labels,
        id2label={i: f"LABEL_{i}" for i in range(num_labels)},
        label2id={f"LABEL_{i}": i for i in range(num_labels)}
    )
    model = BertForTokenClassification.from_pretrained(
        "bert-base-cased", config=config
    )
    return model
