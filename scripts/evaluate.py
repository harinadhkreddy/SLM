"""
Evaluation script for the Small Language Model.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import DataLoader

from config import get_config
from model import create_model
from tokenizer import BPETokenizer
from utils import setup_logging
from evaluation import create_evaluator, print_evaluation_results
from data.datasets import SLMDataset


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Small Language Model")
    
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model checkpoint"
    )
    
    parser.add_argument(
        "--data-files",
        nargs="+",
        required=True,
        help="Paths to evaluation data files"
    )
    
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        required=True,
        help="Path to the tokenizer"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for evaluation"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    
    parser.add_argument(
        "--generation-prompts",
        nargs="*",
        default=[
            "The future of artificial intelligence",
            "In a world where technology",
            "The most important discovery in science"
        ],
        help="Prompts for text generation evaluation"
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Setup logging
    setup_logging("INFO")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting model evaluation...")
    
    # Load model checkpoint
    logger.info(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    # Get config from checkpoint or use default
    if 'config' in checkpoint:
        config = checkpoint['config']
    else:
        logger.warning("No config found in checkpoint, using default medium config")
        config = get_config("medium")
    
    # Override device
    config.device = args.device
    
    # Load tokenizer
    logger.info(f"Loading tokenizer from {args.tokenizer_path}")
    tokenizer = BPETokenizer.load(args.tokenizer_path)
    
    # Create model
    logger.info("Creating model...")
    model = create_model(config)
    
    # Load model weights
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    # Create evaluation dataset
    logger.info("Loading evaluation data...")
    eval_dataset = SLMDataset(args.data_files, tokenizer, config.data.max_length)
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2
    )
    
    logger.info(f"Evaluation samples: {len(eval_dataset)}")
    
    # Create evaluator
    device = torch.device(config.device if config.device != "auto" else "cpu")
    if config.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device("mps")
    
    model.to(device)
    evaluator = create_evaluator(model, tokenizer, device)
    
    # Run comprehensive evaluation
    logger.info("Running comprehensive evaluation...")
    results = evaluator.comprehensive_evaluation(
        eval_loader,
        args.generation_prompts
    )
    
    # Print results
    print_evaluation_results(results)
    
    # Save results
    import json
    results_file = "evaluation_results.json"
    
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if hasattr(obj, 'item'):
            return obj.item()
        elif hasattr(obj, 'tolist'):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        else:
            return obj
    
    results_json = convert_numpy(results)
    
    with open(results_file, 'w') as f:
        json.dump(results_json, f, indent=2)
    
    logger.info(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
