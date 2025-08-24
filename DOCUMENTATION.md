# Small Language Model (SLM) - Complete Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Installation & Setup](#installation--setup)
3. [Project Structure](#project-structure)
4. [Configuration](#configuration)
5. [Data Collection & Preprocessing](#data-collection--preprocessing)
6. [Model Architecture](#model-architecture)
7. [Training Process](#training-process)
8. [Evaluation & Inference](#evaluation--inference)
9. [Usage Examples](#usage-examples)
10. [Advanced Features](#advanced-features)
11. [Troubleshooting](#troubleshooting)
12. [Contributing](#contributing)

## Project Overview

This project implements a Small Language Model (SLM) from scratch using PyTorch. It includes a complete pipeline for:
- **Data Collection**: Automated downloading from Wikipedia, OpenWebText, and BookCorpus
- **Text Preprocessing**: Cleaning, filtering, and tokenization
- **Model Architecture**: Transformer decoder with multi-head attention
- **Training Pipeline**: Comprehensive training with checkpointing and monitoring
- **Evaluation**: Multiple metrics and text generation capabilities

### Key Features
- 🔧 **Configurable Architecture**: Small, Medium, and Large model configurations
- 📊 **Multiple Data Sources**: Wikipedia, OpenWebText, BookCorpus integration
- 🚀 **Custom Tokenizer**: Byte-Pair Encoding (BPE) implementation
- 💾 **Robust Training**: Checkpointing, resuming, mixed precision training
- 📈 **Comprehensive Evaluation**: Perplexity, BLEU scores, and generation quality
- 🎯 **Text Generation**: Multiple sampling strategies (top-k, top-p, temperature)

## Installation & Setup

### Prerequisites
- Python 3.8 or higher
- CUDA-compatible GPU (recommended) or CPU
- At least 8GB RAM (16GB+ recommended for larger models)
- 10GB+ free disk space for datasets

### Step 1: Clone and Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd SLM

# Create virtual environment
python -m venv slm_env
source slm_env/bin/activate  # On Windows: slm_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Install Additional Dependencies (Optional)

For faster training and advanced features:

```bash
# For distributed training
pip install accelerate

# For even faster training (if compatible)
pip install deepspeed

# For enhanced text processing
python -m spacy download en_core_web_sm
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Project Structure

```
SLM/
├── README.md                 # Basic project information
├── DOCUMENTATION.md          # This comprehensive guide
├── requirements.txt          # Python dependencies
├── config.py                # Configuration classes and presets
│
├── data/                    # Data directory
│   ├── raw/                 # Raw downloaded data
│   ├── processed/           # Cleaned and preprocessed data
│   └── datasets.py          # Data collection and preprocessing
│
├── src/                     # Source code
│   ├── __init__.py
│   ├── model.py             # Transformer model implementation
│   ├── tokenizer.py         # BPE tokenizer implementation
│   ├── trainer.py           # Training logic and utilities
│   ├── evaluation.py        # Evaluation metrics and generation
│   └── utils.py             # Utility functions
│
├── scripts/                 # Executable scripts
│   ├── download_data.py     # Data downloading script
│   ├── train.py             # Main training script
│   ├── evaluate.py          # Evaluation script
│   └── generate.py          # Text generation script
│
├── models/                  # Model storage
│   ├── checkpoints/         # Training checkpoints
│   ├── final/               # Final trained models
│   └── tokenizer/           # Tokenizer files
│
└── logs/                    # Training logs and metrics
```

## Configuration

The project uses a comprehensive configuration system with three predefined sizes:

### Model Configurations

| Parameter | Small | Medium | Large |
|-----------|-------|--------|-------|
| Hidden Dimension (d_model) | 256 | 512 | 768 |
| Attention Heads | 4 | 8 | 12 |
| Layers | 4 | 6 | 12 |
| Feed-Forward Dimension | 1024 | 2048 | 3072 |
| Max Sequence Length | 256 | 512 | 1024 |
| Parameters | ~10M | ~40M | ~120M |

### Key Configuration Classes

```python
from config import get_config, ModelConfig, TrainingConfig, DataConfig

# Load predefined configuration
config = get_config("medium")  # "small", "medium", or "large"

# Access specific configurations
print(f"Model dimension: {config.model.d_model}")
print(f"Batch size: {config.training.batch_size}")
print(f"Data sources: {config.data.data_sources}")
```

### Custom Configuration

```python
from config import Config, ModelConfig, TrainingConfig

# Create custom configuration
custom_config = Config(
    model=ModelConfig(
        d_model=384,
        n_heads=6,
        n_layers=8,
        vocab_size=32000
    ),
    training=TrainingConfig(
        batch_size=24,
        learning_rate=3e-4,
        max_epochs=15
    )
)
```

## Data Collection & Preprocessing

### Supported Data Sources

1. **Wikipedia**: High-quality encyclopedic content
2. **OpenWebText**: Diverse web content (Reddit links)
3. **BookCorpus**: Literary texts and books

### Data Collection Process

#### Automatic Data Collection

```bash
# Download and preprocess data from all sources
python scripts/download_data.py --sources wikipedia openwebtext bookcorpus

# Download specific source with custom parameters
python scripts/download_data.py --sources wikipedia --num-articles 10000
```

#### Manual Data Collection

```python
from data.datasets import TextDataCollector, TextPreprocessor

# Initialize collector
collector = TextDataCollector("data/raw")

# Download Wikipedia articles
wiki_file = collector.download_wikipedia_sample(num_articles=5000)

# Download OpenWebText
owt_file = collector.download_openwebtext_sample(num_samples=10000)

# Preprocess the data
preprocessor = TextPreprocessor(min_length=50, max_length=10000)
processed_count = preprocessor.process_file(wiki_file, "data/processed/wiki_clean.jsonl")
```

### Data Preprocessing Pipeline

The preprocessing pipeline includes:

1. **Text Cleaning**:
   - Remove excessive whitespace
   - Filter out URLs and email addresses
   - Remove repeated character sequences
   - Normalize text formatting

2. **Quality Filtering**:
   - Minimum text length (default: 50 characters)
   - Maximum text length (default: 10,000 characters)
   - Minimum word count (10 words)
   - Character diversity check

3. **Format Standardization**:
   - Convert to JSONL format
   - UTF-8 encoding
   - Consistent field naming

### Data Format

Processed data is stored in JSONL format:

```json
{"title": "Article Title", "content": "Article content...", "source": "wikipedia"}
{"content": "Text content...", "source": "openwebtext"}
```

## Model Architecture

### Transformer Decoder Architecture

The SLM uses a decoder-only transformer architecture similar to GPT:

```
Input Tokens
    ↓
Token Embeddings + Position Embeddings
    ↓
Dropout
    ↓
Transformer Block 1
    ├── Multi-Head Self-Attention
    ├── Layer Normalization
    ├── Feed-Forward Network
    └── Layer Normalization
    ↓
... (N layers)
    ↓
Final Layer Normalization
    ↓
Language Modeling Head
    ↓
Output Logits
```

### Key Components

#### 1. Multi-Head Attention
- Scaled dot-product attention
- Causal masking for autoregressive generation
- Configurable number of attention heads

#### 2. Position Embeddings
- Learned positional embeddings
- Support for sequences up to max_seq_length

#### 3. Feed-Forward Networks
- Two linear transformations with activation
- GELU activation function (configurable)
- Dropout for regularization

#### 4. Layer Normalization
- Applied before attention and feed-forward layers
- Configurable epsilon for numerical stability

### Model Creation

```python
from src.model import create_model
from config import get_config

# Create model from configuration
config = get_config("medium")
model = create_model(config)

print(f"Model parameters: {model.get_num_params():,}")
print(f"Trainable parameters: {model.get_num_trainable_params():,}")
```

## Training Process

### Quick Start Training

```bash
# Train with default medium configuration
python scripts/train.py

# Train with specific configuration and data sources
python scripts/train.py --config large --data-sources wikipedia openwebtext

# Resume training from checkpoint
python scripts/train.py --resume-from models/checkpoints/checkpoint_epoch_5.pt

# Enable Weights & Biases logging
python scripts/train.py --wandb
```

### Training Pipeline

1. **Data Preparation**:
   - Download and preprocess data
   - Train or load tokenizer
   - Create PyTorch datasets and data loaders

2. **Model Initialization**:
   - Create model from configuration
   - Initialize weights using Xavier/Glorot initialization
   - Set up optimizer and learning rate scheduler

3. **Training Loop**:
   - Forward pass with teacher forcing
   - Calculate cross-entropy loss
   - Backward pass and gradient clipping
   - Optimizer step with learning rate scheduling

4. **Monitoring & Checkpointing**:
   - Log training metrics every N steps
   - Evaluate on validation set every N steps
   - Save checkpoints every N steps
   - Early stopping based on validation loss

### Training Configuration

```python
from config import TrainingConfig

training_config = TrainingConfig(
    batch_size=32,           # Batch size
    learning_rate=5e-4,      # Initial learning rate
    weight_decay=0.01,       # L2 regularization
    max_epochs=10,           # Maximum training epochs
    warmup_steps=1000,       # Learning rate warmup
    max_grad_norm=1.0,       # Gradient clipping
    use_amp=True,            # Mixed precision training
    save_every=1000,         # Checkpoint frequency
    eval_every=500,          # Evaluation frequency
    log_every=100            # Logging frequency
)
```

### Advanced Training Features

#### Mixed Precision Training
Automatically enabled for faster training and reduced memory usage:

```python
# Enabled by default in TrainingConfig
config.training.use_amp = True
```

#### Learning Rate Scheduling
Cosine annealing with warmup:

```python
config.training.lr_scheduler = "cosine"
config.training.warmup_steps = 1000
config.training.min_lr_ratio = 0.1
```

#### Gradient Clipping
Prevents gradient explosion:

```python
config.training.max_grad_norm = 1.0
```

### Monitoring Training

#### TensorBoard Logging
```bash
# Start TensorBoard
tensorboard --logdir logs/

# View at http://localhost:6006
```

#### Weights & Biases Integration
```bash
# Train with W&B logging
python scripts/train.py --wandb

# Set project name in config
config.wandb_project = "my-slm-project"
```

## Evaluation & Inference

### Evaluation Metrics

The project includes comprehensive evaluation metrics:

1. **Perplexity**: Measures how well the model predicts the next token
2. **BLEU Score**: Evaluates generated text quality
3. **Generation Quality**: Human-readable text generation examples

### Running Evaluation

```bash
# Evaluate trained model
python scripts/evaluate.py --model-path models/final/final_model.pt

# Evaluation only mode during training
python scripts/train.py --eval-only --resume-from models/checkpoints/latest.pt
```

### Text Generation

#### Command Line Generation

```bash
# Generate text with prompts
python scripts/generate.py --model-path models/final/final_model.pt \
                          --prompt "The future of artificial intelligence" \
                          --max-length 100 \
                          --temperature 0.8
```

#### Programmatic Generation

```python
from src.model import SmallLanguageModel
from src.tokenizer import BPETokenizer
import torch

# Load model and tokenizer
model = SmallLanguageModel.load("models/final/final_model.pt")
tokenizer = BPETokenizer.load("models/tokenizer")

# Prepare input
prompt = "The future of artificial intelligence"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

# Generate text
with torch.no_grad():
    generated = model.generate(
        input_ids,
        max_length=100,
        temperature=0.8,
        top_k=50,
        top_p=0.9,
        do_sample=True
    )

# Decode generated text
generated_text = tokenizer.decode(generated[0])
print(generated_text)
```

### Generation Parameters

| Parameter | Description | Default | Range |
|-----------|-------------|---------|-------|
| `max_length` | Maximum tokens to generate | 100 | 1-1024 |
| `temperature` | Sampling temperature | 1.0 | 0.1-2.0 |
| `top_k` | Top-k sampling | None | 1-vocab_size |
| `top_p` | Nucleus sampling | None | 0.0-1.0 |
| `do_sample` | Use sampling vs greedy | True | True/False |

## Usage Examples

### Example 1: Quick Training

```bash
# Complete training pipeline with small model
python scripts/train.py --config small --data-sources wikipedia
```

### Example 2: Custom Training Configuration

```python
from config import Config, ModelConfig, TrainingConfig
from scripts.train import main

# Create custom configuration
config = Config(
    model=ModelConfig(d_model=384, n_heads=6, n_layers=8),
    training=TrainingConfig(batch_size=16, learning_rate=3e-4)
)

# Train with custom config (modify train.py to accept config object)
```

### Example 3: Batch Text Generation

```python
import torch
from src.model import SmallLanguageModel
from src.tokenizer import BPETokenizer

# Load model
model = SmallLanguageModel.load("models/final/final_model.pt")
tokenizer = BPETokenizer.load("models/tokenizer")

# Multiple prompts
prompts = [
    "The benefits of renewable energy",
    "In the year 2050, technology will",
    "The most important scientific discovery"
]

# Generate for all prompts
for prompt in prompts:
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    generated = model.generate(input_ids, max_length=50, temperature=0.7)
    text = tokenizer.decode(generated[0])
    print(f"Prompt: {prompt}")
    print(f"Generated: {text}\n")
```

### Example 4: Fine-tuning on Custom Data

```python
from data.datasets import SLMDataset
from src.trainer import create_trainer

# Prepare custom dataset
custom_texts = ["Your custom text data here..."]
dataset = SLMDataset(custom_texts, tokenizer, max_length=512)

# Create trainer
trainer = create_trainer(model, config, tokenizer)

# Fine-tune
trainer.train(custom_dataloader, val_dataloader)
```

## Advanced Features

### 1. Distributed Training

```bash
# Multi-GPU training with accelerate
accelerate config  # Configure distributed setup
accelerate launch scripts/train.py --config large
```

### 2. Custom Tokenizer Training

```python
from src.tokenizer import train_tokenizer

# Train custom tokenizer
texts = ["Your training texts..."]
tokenizer = train_tokenizer(
    texts,
    vocab_size=50000,
    min_frequency=3,
    save_path="models/custom_tokenizer"
)
```

### 3. Model Quantization

```python
import torch

# Load model
model = SmallLanguageModel.load("models/final/final_model.pt")

# Quantize for inference
quantized_model = torch.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8
)

# Save quantized model
torch.save(quantized_model, "models/final/quantized_model.pt")
```

### 4. ONNX Export

```python
import torch
import torch.onnx

# Export to ONNX
dummy_input = torch.randint(0, 1000, (1, 10))
torch.onnx.export(
    model,
    dummy_input,
    "models/final/model.onnx",
    export_params=True,
    opset_version=11,
    input_names=['input_ids'],
    output_names=['logits']
)
```

## Troubleshooting

### Common Issues

#### 1. Out of Memory Errors

**Problem**: CUDA out of memory during training

**Solutions**:
```bash
# Reduce batch size
python scripts/train.py --config small  # Use smaller model

# Enable gradient checkpointing (modify trainer.py)
# Use mixed precision training (enabled by default)
```

#### 2. Slow Data Loading

**Problem**: Data loading is the bottleneck

**Solutions**:
```python
# Increase number of workers
config.training.num_workers = 8

# Enable memory pinning
config.training.pin_memory = True

# Preprocess data in advance
python scripts/download_data.py  # Run separately
```

#### 3. Poor Generation Quality

**Problem**: Generated text is repetitive or nonsensical

**Solutions**:
```python
# Adjust generation parameters
generated = model.generate(
    input_ids,
    temperature=0.8,    # Increase for more creativity
    top_k=50,          # Limit vocabulary
    top_p=0.9,         # Nucleus sampling
    repetition_penalty=1.1  # Reduce repetition
)

# Train for more epochs
# Use larger model configuration
# Increase training data quality
```

#### 4. Training Instability

**Problem**: Loss spikes or NaN values

**Solutions**:
```python
# Reduce learning rate
config.training.learning_rate = 1e-4

# Increase gradient clipping
config.training.max_grad_norm = 0.5

# Use learning rate warmup
config.training.warmup_steps = 2000
```

### Performance Optimization

#### Memory Optimization
- Use gradient checkpointing for large models
- Enable mixed precision training
- Optimize batch size for your GPU memory
- Use gradient accumulation for effective larger batches

#### Speed Optimization
- Use multiple GPUs with distributed training
- Optimize data loading with more workers
- Use compiled models (PyTorch 2.0+)
- Consider using DeepSpeed for very large models

### Debugging Tips

#### 1. Enable Debug Logging
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

#### 2. Validate Data Pipeline
```python
# Check data loading
from data.datasets import create_dataset
raw_files, processed_files = create_dataset(["wikipedia"])
print(f"Processed files: {processed_files}")
```

#### 3. Test Model Forward Pass
```python
# Test model with dummy data
batch_size, seq_len = 2, 10
input_ids = torch.randint(0, config.model.vocab_size, (batch_size, seq_len))
outputs = model(input_ids)
print(f"Output shape: {outputs['logits'].shape}")
```

## Contributing

### Development Setup

```bash
# Install development dependencies
pip install black flake8 pytest

# Format code
black src/ scripts/

# Lint code
flake8 src/ scripts/

# Run tests
pytest tests/
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints where possible
- Add docstrings to all functions and classes
- Keep functions focused and modular

### Adding New Features

1. **New Data Sources**: Extend `TextDataCollector` in `data/datasets.py`
2. **New Model Architectures**: Modify `src/model.py`
3. **New Evaluation Metrics**: Add to `src/evaluation.py`
4. **New Training Strategies**: Extend `src/trainer.py`

### Testing

```python
# Example test structure
def test_model_forward():
    config = get_config("small")
    model = create_model(config)
    
    input_ids = torch.randint(0, config.model.vocab_size, (2, 10))
    outputs = model(input_ids)
    
    assert outputs["logits"].shape == (2, 10, config.model.vocab_size)
```

---

## Conclusion

This documentation provides a comprehensive guide to using the Small Language Model project. The modular design allows for easy customization and extension, while the robust training pipeline ensures reliable results.

For additional support or questions, please refer to the project's issue tracker or contribute to the documentation.

**Happy training! 🚀**
