"""
Configuration file for the Small Language Model (SLM) project.
Contains model architecture, training, and data processing parameters.
"""

import os
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Model size configurations
    vocab_size: int = 32000
    max_seq_length: int = 512
    d_model: int = 512  # Hidden dimension
    n_heads: int = 8    # Number of attention heads
    n_layers: int = 6   # Number of transformer layers
    d_ff: int = 2048    # Feed-forward dimension
    dropout: float = 0.1
    
    # Activation function
    activation: str = "gelu"
    
    # Position encoding
    max_position_embeddings: int = 1024
    
    # Layer normalization
    layer_norm_eps: float = 1e-5
    
    # Initialization
    initializer_range: float = 0.02


@dataclass
class TrainingConfig:
    """Training configuration."""
    # Training parameters
    batch_size: int = 32
    learning_rate: float = 5e-4
    weight_decay: float = 0.01
    max_epochs: int = 10
    warmup_steps: int = 1000
    max_steps: Optional[int] = None
    
    # Optimization
    optimizer: str = "adamw"
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    
    # Learning rate scheduling
    lr_scheduler: str = "cosine"
    min_lr_ratio: float = 0.1
    
    # Gradient clipping
    max_grad_norm: float = 1.0
    
    # Checkpointing
    save_every: int = 1000
    eval_every: int = 500
    log_every: int = 100
    
    # Mixed precision training
    use_amp: bool = True
    
    # Data loading
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class DataConfig:
    """Data processing configuration."""
    # Data sources
    data_sources: List[str] = None
    
    # Tokenization
    tokenizer_type: str = "bpe"  # byte-pair encoding
    vocab_size: int = 32000
    min_frequency: int = 2
    
    # Text processing
    max_length: int = 512
    stride: int = 256  # For sliding window
    
    # Data splits
    train_split: float = 0.9
    val_split: float = 0.05
    test_split: float = 0.05
    
    # Preprocessing
    lowercase: bool = False
    remove_special_chars: bool = False
    min_text_length: int = 50
    max_text_length: int = 10000
    
    def __post_init__(self):
        if self.data_sources is None:
            self.data_sources = [
                "wikipedia",
                "openwebtext",
                "bookcorpus"
            ]


@dataclass
class PathConfig:
    """File and directory paths."""
    # Base directories
    project_root: str = os.getcwd()
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    
    # Data subdirectories
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    
    # Model subdirectories
    checkpoints_dir: str = "models/checkpoints"
    final_models_dir: str = "models/final"
    
    # Specific files
    tokenizer_path: str = "models/tokenizer"
    vocab_file: str = "models/vocab.json"
    merges_file: str = "models/merges.txt"
    
    def __post_init__(self):
        # Create directories if they don't exist
        dirs_to_create = [
            self.data_dir,
            self.models_dir,
            self.logs_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.checkpoints_dir,
            self.final_models_dir
        ]
        
        for dir_path in dirs_to_create:
            os.makedirs(dir_path, exist_ok=True)


@dataclass
class Config:
    """Main configuration class combining all configs."""
    model: ModelConfig = None
    training: TrainingConfig = None
    data: DataConfig = None
    paths: PathConfig = None
    
    # Device configuration
    device: str = "auto"  # auto, cpu, cuda, mps
    seed: int = 42
    
    # Logging
    log_level: str = "INFO"
    use_wandb: bool = False
    wandb_project: str = "slm-training"
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.training is None:
            self.training = TrainingConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.paths is None:
            self.paths = PathConfig()
        
        # Ensure vocab sizes match
        self.model.vocab_size = self.data.vocab_size


# Predefined model configurations
SMALL_CONFIG = Config(
    model=ModelConfig(
        d_model=256,
        n_heads=4,
        n_layers=4,
        d_ff=1024,
        max_seq_length=256
    ),
    training=TrainingConfig(
        batch_size=64,
        learning_rate=1e-3,
        max_epochs=5
    )
)

MEDIUM_CONFIG = Config(
    model=ModelConfig(
        d_model=512,
        n_heads=8,
        n_layers=6,
        d_ff=2048,
        max_seq_length=512
    ),
    training=TrainingConfig(
        batch_size=32,
        learning_rate=5e-4,
        max_epochs=10
    )
)

LARGE_CONFIG = Config(
    model=ModelConfig(
        d_model=768,
        n_heads=12,
        n_layers=12,
        d_ff=3072,
        max_seq_length=1024
    ),
    training=TrainingConfig(
        batch_size=16,
        learning_rate=2e-4,
        max_epochs=15
    )
)


def get_config(size: str = "medium") -> Config:
    """Get configuration by size."""
    configs = {
        "small": SMALL_CONFIG,
        "medium": MEDIUM_CONFIG,
        "large": LARGE_CONFIG
    }
    
    if size not in configs:
        raise ValueError(f"Unknown config size: {size}. Available: {list(configs.keys())}")
    
    return configs[size]


if __name__ == "__main__":
    # Test configuration
    config = get_config("medium")
    print(f"Model config: {config.model}")
    print(f"Training config: {config.training}")
    print(f"Data config: {config.data}")
