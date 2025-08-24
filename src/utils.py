"""
Utility functions for the Small Language Model project.
"""

import os
import random
import logging
from typing import Optional, Dict, Any
from pathlib import Path

import torch
import numpy as np

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed}")


def get_device(device_str: str = "auto") -> torch.device:
    """Get the appropriate device for training."""
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using MPS device (Apple Silicon)")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU device")
    else:
        device = torch.device(device_str)
        logger.info(f"Using specified device: {device}")
    
    return device


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def format_number(num: int) -> str:
    """Format large numbers with appropriate suffixes."""
    if num >= 1e9:
        return f"{num / 1e9:.1f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.1f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.1f}K"
    else:
        return str(num)


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
                   epoch: int, step: int, loss: float, filepath: str,
                   **kwargs):
    """Save training checkpoint."""
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'epoch': epoch,
        'step': step,
        'loss': loss,
        **kwargs
    }
    
    # Create directory if it doesn't exist
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(checkpoint, filepath)
    logger.info(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath: str, model: torch.nn.Module,
                   optimizer: Optional[torch.optim.Optimizer] = None,
                   scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                   device: Optional[torch.device] = None) -> Dict[str, Any]:
    """Load training checkpoint."""
    if device is None:
        device = torch.device('cpu')
    
    checkpoint = torch.load(filepath, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    logger.info(f"Checkpoint loaded from {filepath}")
    
    return checkpoint


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=[
            logging.StreamHandler(),
        ]
    )
    
    # Add file handler if specified
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(log_format))
        logging.getLogger().addHandler(file_handler)
    
    logger.info("Logging setup complete")


def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage."""
    memory_info = {}
    
    # CPU memory
    try:
        import psutil
        process = psutil.Process(os.getpid())
        memory_info['cpu_memory_mb'] = process.memory_info().rss / 1024 / 1024
    except ImportError:
        memory_info['cpu_memory_mb'] = 0.0
    
    # GPU memory
    if torch.cuda.is_available():
        memory_info['gpu_memory_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
        memory_info['gpu_memory_cached_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
    else:
        memory_info['gpu_memory_mb'] = 0.0
        memory_info['gpu_memory_cached_mb'] = 0.0
    
    return memory_info


def create_directories(config) -> None:
    """Create necessary directories for the project."""
    directories = [
        config.paths.data_dir,
        config.paths.models_dir,
        config.paths.logs_dir,
        config.paths.raw_data_dir,
        config.paths.processed_data_dir,
        config.paths.checkpoints_dir,
        config.paths.final_models_dir
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created directory: {directory}")


def calculate_model_size(model: torch.nn.Module) -> Dict[str, float]:
    """Calculate model size in MB."""
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / 1024 / 1024
    
    return {
        'total_size_mb': size_mb,
        'param_size_mb': param_size / 1024 / 1024,
        'buffer_size_mb': buffer_size / 1024 / 1024
    }


def print_model_summary(model: torch.nn.Module, input_shape: tuple = None):
    """Print a summary of the model architecture."""
    print("=" * 80)
    print("MODEL SUMMARY")
    print("=" * 80)
    
    # Parameter counts
    param_counts = count_parameters(model)
    print(f"Total parameters: {format_number(param_counts['total'])}")
    print(f"Trainable parameters: {format_number(param_counts['trainable'])}")
    print(f"Non-trainable parameters: {format_number(param_counts['non_trainable'])}")
    
    # Model size
    size_info = calculate_model_size(model)
    print(f"Model size: {size_info['total_size_mb']:.2f} MB")
    
    # Architecture
    print("\nModel Architecture:")
    print("-" * 40)
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # Leaf modules only
            param_count = sum(p.numel() for p in module.parameters())
            if param_count > 0:
                print(f"{name}: {module.__class__.__name__} ({format_number(param_count)} params)")
    
    print("=" * 80)


def validate_config(config) -> bool:
    """Validate configuration parameters."""
    errors = []
    
    # Model validation
    if config.model.vocab_size <= 0:
        errors.append("vocab_size must be positive")
    
    if config.model.d_model <= 0:
        errors.append("d_model must be positive")
    
    if config.model.n_heads <= 0:
        errors.append("n_heads must be positive")
    
    if config.model.d_model % config.model.n_heads != 0:
        errors.append("d_model must be divisible by n_heads")
    
    if config.model.n_layers <= 0:
        errors.append("n_layers must be positive")
    
    # Training validation
    if config.training.batch_size <= 0:
        errors.append("batch_size must be positive")
    
    if config.training.learning_rate <= 0:
        errors.append("learning_rate must be positive")
    
    if config.training.max_epochs <= 0:
        errors.append("max_epochs must be positive")
    
    # Data validation
    if config.data.vocab_size != config.model.vocab_size:
        errors.append("vocab_size mismatch between model and data config")
    
    if errors:
        logger.error("Configuration validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        return False
    
    logger.info("Configuration validation passed")
    return True


def cleanup_checkpoints(checkpoint_dir: str, keep_last_n: int = 5):
    """Clean up old checkpoints, keeping only the last N."""
    checkpoint_path = Path(checkpoint_dir)
    
    if not checkpoint_path.exists():
        return
    
    # Find all checkpoint files
    checkpoint_files = list(checkpoint_path.glob("checkpoint_step_*.pt"))
    
    if len(checkpoint_files) <= keep_last_n:
        return
    
    # Sort by modification time
    checkpoint_files.sort(key=lambda x: x.stat().st_mtime)
    
    # Remove old checkpoints
    files_to_remove = checkpoint_files[:-keep_last_n]
    
    for file_path in files_to_remove:
        try:
            file_path.unlink()
            logger.info(f"Removed old checkpoint: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to remove checkpoint {file_path}: {e}")


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test device detection
    device = get_device()
    print(f"Device: {device}")
    
    # Test memory usage
    memory = get_memory_usage()
    print(f"Memory usage: {memory}")
    
    # Test number formatting
    numbers = [1234, 1234567, 1234567890]
    for num in numbers:
        print(f"{num} -> {format_number(num)}")
    
    print("Utility functions test complete!")
