# Small Language Model (SLM) from Scratch

This project implements a Small Language Model from scratch using PyTorch, including data collection, preprocessing, model architecture, training, and evaluation.

## Project Structure

```
SLM/
├── README.md
├── requirements.txt
├── config.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── datasets.py
├── src/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── model.py
│   ├── trainer.py
│   ├── utils.py
│   └── evaluation.py
├── scripts/
│   ├── download_data.py
│   ├── preprocess_data.py
│   ├── train.py
│   └── evaluate.py
├── notebooks/
│   └── exploration.ipynb
└── models/
    └── checkpoints/
```

## Features

- Custom tokenizer implementation
- Transformer-based architecture
- Multiple data sources (Wikipedia, OpenWebText, etc.)
- Comprehensive training pipeline
- Evaluation metrics and benchmarks
- Model checkpointing and resuming

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Download data: `python scripts/download_data.py`
3. Preprocess data: `python scripts/preprocess_data.py`
4. Train model: `python scripts/train.py`
5. Evaluate model: `python scripts/evaluate.py`

## Model Architecture

- Transformer decoder architecture
- Multi-head attention
- Position embeddings
- Layer normalization
- Configurable model size (small, medium, large)
