"""
Main training script for the Small Language Model.
This script handles the complete training pipeline from data loading to model training.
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

from config import get_config, validate_config
from model import create_model
from tokenizer import BPETokenizer, train_tokenizer
from trainer import create_trainer
from utils import set_seed, setup_logging, create_directories, print_model_summary
from evaluation import create_evaluator, print_evaluation_results
from data.datasets import create_dataset, SLMDataset


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train Small Language Model")
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="medium",
        choices=["small", "medium", "large"],
        help="Model configuration size"
    )
    
    parser.add_argument(
        "--data-sources",
        nargs="+",
        default=["wikipedia"],
        choices=["wikipedia", "openwebtext", "bookcorpus"],
        help="Data sources to use for training"
    )
    
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Only run evaluation, don't train"
    )
    
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Enable Weights & Biases logging"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    return parser.parse_args()


def prepare_data(config, force_retrain_tokenizer=False):
    """Prepare training data and tokenizer."""
    logger = logging.getLogger(__name__)
    
    # Create dataset
    logger.info("Creating dataset...")
    raw_files, processed_files = create_dataset(
        config.data.data_sources, 
        config.paths.data_dir
    )
    
    if not processed_files:
        raise ValueError("No processed data files found. Check data sources and preprocessing.")
    
    logger.info(f"Found {len(processed_files)} processed data files")
    
    # Load texts for tokenizer training
    texts = []
    for file_path in processed_files:
        with open(file_path, 'r', encoding='utf-8') as f:
            import json
            for line in f:
                try:
                    data = json.loads(line.strip())
                    content = data.get('content', '')
                    if content:
                        texts.append(content)
                except json.JSONDecodeError:
                    continue
    
    logger.info(f"Loaded {len(texts)} texts for tokenizer training")
    
    # Train or load tokenizer
    tokenizer_path = config.paths.tokenizer_path
    
    if not os.path.exists(tokenizer_path) or force_retrain_tokenizer:
        logger.info("Training tokenizer...")
        tokenizer = train_tokenizer(
            texts[:10000],  # Use subset for faster training
            vocab_size=config.data.vocab_size,
            save_path=tokenizer_path
        )
    else:
        logger.info("Loading existing tokenizer...")
        tokenizer = BPETokenizer.load(tokenizer_path)
    
    # Create datasets
    logger.info("Creating PyTorch datasets...")
    full_dataset = SLMDataset(processed_files, tokenizer, config.data.max_length)
    
    # Split into train/val/test
    train_dataset, val_dataset = full_dataset.get_train_val_split(val_ratio=0.1)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    return tokenizer, train_loader, val_loader


def main():
    """Main training function."""
    args = parse_args()
    
    # Setup logging
    log_file = f"logs/train_{args.config}.log"
    setup_logging(args.log_level, log_file)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting SLM training...")
    logger.info(f"Arguments: {args}")
    
    # Set random seed
    set_seed(args.seed)
    
    # Load configuration
    config = get_config(args.config)
    config.data.data_sources = args.data_sources
    config.use_wandb = args.wandb
    config.device = args.device
    config.seed = args.seed
    
    # Validate configuration
    if not validate_config(config):
        logger.error("Configuration validation failed")
        return
    
    # Create directories
    create_directories(config)
    
    # Prepare data
    logger.info("Preparing data...")
    tokenizer, train_loader, val_loader = prepare_data(config)
    
    # Create model
    logger.info("Creating model...")
    model = create_model(config)
    
    # Print model summary
    print_model_summary(model)
    
    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(model, config, tokenizer)
    
    # Resume from checkpoint if specified
    if args.resume_from:
        logger.info(f"Resuming from checkpoint: {args.resume_from}")
        trainer.load_checkpoint(args.resume_from)
    
    # Evaluation only mode
    if args.eval_only:
        logger.info("Running evaluation only...")
        
        # Create evaluator
        evaluator = create_evaluator(model, tokenizer, trainer.device)
        
        # Run evaluation
        generation_prompts = [
            "The future of artificial intelligence",
            "In a world where technology",
            "The most important discovery in science",
            "Climate change is a global challenge that",
            "The benefits of renewable energy include"
        ]
        
        results = evaluator.comprehensive_evaluation(
            val_loader, 
            generation_prompts
        )
        
        # Print results
        print_evaluation_results(results)
        
        # Save results
        import json
        results_file = config.paths.logs_dir + "/evaluation_results.json"
        
        # Convert numpy types to native Python types for JSON serialization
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
        
        logger.info(f"Evaluation results saved to {results_file}")
        return
    
    # Training mode
    logger.info("Starting training...")
    
    try:
        # Train the model
        trainer.train(train_loader, val_loader)
        
        logger.info("Training completed successfully!")
        
        # Final evaluation
        logger.info("Running final evaluation...")
        evaluator = create_evaluator(model, tokenizer, trainer.device)
        
        generation_prompts = [
            "The future of artificial intelligence",
            "In a world where technology",
            "The most important discovery in science"
        ]
        
        results = evaluator.comprehensive_evaluation(
            val_loader, 
            generation_prompts
        )
        
        print_evaluation_results(results)
        
        # Save final model
        final_model_path = os.path.join(config.paths.final_models_dir, "final_model.pt")
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': config,
            'tokenizer_path': config.paths.tokenizer_path,
            'evaluation_results': results
        }, final_model_path)
        
        logger.info(f"Final model saved to {final_model_path}")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        
        # Save checkpoint on interruption
        trainer.save_checkpoint(config.paths.checkpoints_dir)
        logger.info("Checkpoint saved before exit")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
