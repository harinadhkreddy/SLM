"""
Small Language Model (SLM) package.
"""

__version__ = "1.0.0"
__author__ = "SLM Team"
__description__ = "A Small Language Model implementation from scratch"

from .model import SmallLanguageModel, create_model
from .tokenizer import BPETokenizer, train_tokenizer
from .trainer import SLMTrainer, create_trainer
from .evaluation import LanguageModelEvaluator, create_evaluator
from .utils import set_seed, get_device, setup_logging

__all__ = [
    "SmallLanguageModel",
    "create_model",
    "BPETokenizer", 
    "train_tokenizer",
    "SLMTrainer",
    "create_trainer",
    "LanguageModelEvaluator",
    "create_evaluator",
    "set_seed",
    "get_device",
    "setup_logging"
]
