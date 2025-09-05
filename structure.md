```
geotagging-nlp/
├── data/
│   ├── raw/                  # Original annotated text files (e.g. CONLL format)
│   └── processed/            # Tokenized and labeled JSONL files
├── models/                   # Saved checkpoints and metrics
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py # Load, tokenize, and convert raw annotations
│   ├── model.py              # Transformer classification head
│   ├── train.py              # Training and evaluation loop
│   └── infer.py              # Inference on new text
├── requirements.txt          # Python dependencies
└── README.md                 # Project overview & setup
```
