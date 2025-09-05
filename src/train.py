import torch
from transformers import Trainer, TrainingArguments, DataCollatorForTokenClassification
from datasets import load_metric
from data_preprocessing import load_dataset
from model import build_model

def compute_metrics(p):
    metric = load_metric("seqeval")
    predictions, labels = p
    preds = predictions.argmax(-1)
    results = []
    for pred_seq, label_seq in zip(preds, labels):
        results.append({
            'predictions': [model.config.id2label[p] for p in pred_seq],
            'references': [model.config.id2label[l] for l in label_seq]
        })
    return metric.compute(
        predictions=[r['predictions'] for r in results],
        references=[r['references'] for r in results]
    )

def main():
    train_ds = load_dataset("../data/processed/train.jsonl")
    eval_ds  = load_dataset("../data/processed/dev.jsonl")

    model = build_model(num_labels=train_ds.features['labels'].feature.num_classes)

    args = TrainingArguments(
        output_dir="../models/bert-geotag",
        evaluation_strategy="epoch",
        learning_rate=3e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=5,
        weight_decay=0.01,
        save_total_limit=2,
        logging_dir="../models/logs/"
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=model.config.tokenizer)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model()

if __name__ == "__main__":
    main()
