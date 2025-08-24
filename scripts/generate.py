"""
Text generation script for the Small Language Model.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import torch

from config import get_config
from model import create_model
from tokenizer import BPETokenizer
from utils import setup_logging, get_device


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Generate text with Small Language Model")
    
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model checkpoint"
    )
    
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        required=True,
        help="Path to the tokenizer"
    )
    
    parser.add_argument(
        "--prompt",
        type=str,
        default="The future of artificial intelligence",
        help="Text prompt for generation"
    )
    
    parser.add_argument(
        "--max-length",
        type=int,
        default=100,
        help="Maximum length of generated text"
    )
    
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature (higher = more random)"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k sampling parameter"
    )
    
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p (nucleus) sampling parameter"
    )
    
    parser.add_argument(
        "--num-samples",
        type=int,
        default=3,
        help="Number of samples to generate"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)"
    )
    
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    
    return parser.parse_args()


def generate_text(model, tokenizer, prompt, device, **generation_kwargs):
    """Generate text from a prompt."""
    model.eval()
    
    # Encode prompt
    inputs = tokenizer(prompt, return_tensors='pt')
    input_ids = inputs['input_ids'].to(device)
    
    # Generate
    with torch.no_grad():
        generated = model.generate(
            input_ids,
            pad_token_id=tokenizer.special_tokens.get('<pad>', 0),
            eos_token_id=tokenizer.special_tokens.get('<eos>', None),
            **generation_kwargs
        )
    
    # Decode
    generated_text = tokenizer.decode(generated[0].cpu().tolist())
    
    return generated_text


def interactive_mode(model, tokenizer, device, generation_kwargs):
    """Run interactive text generation."""
    print("=" * 60)
    print("Interactive Text Generation")
    print("=" * 60)
    print("Enter prompts to generate text. Type 'quit' to exit.")
    print("Commands:")
    print("  - 'temp X' to set temperature to X")
    print("  - 'length X' to set max length to X")
    print("  - 'samples X' to set number of samples to X")
    print("=" * 60)
    
    while True:
        try:
            prompt = input("\nPrompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            
            # Handle commands
            if prompt.startswith('temp '):
                try:
                    temp = float(prompt.split()[1])
                    generation_kwargs['temperature'] = temp
                    print(f"Temperature set to {temp}")
                    continue
                except (IndexError, ValueError):
                    print("Invalid temperature. Use: temp 0.8")
                    continue
            
            elif prompt.startswith('length '):
                try:
                    length = int(prompt.split()[1])
                    generation_kwargs['max_length'] = length
                    print(f"Max length set to {length}")
                    continue
                except (IndexError, ValueError):
                    print("Invalid length. Use: length 100")
                    continue
            
            elif prompt.startswith('samples '):
                try:
                    samples = int(prompt.split()[1])
                    generation_kwargs['num_samples'] = samples
                    print(f"Number of samples set to {samples}")
                    continue
                except (IndexError, ValueError):
                    print("Invalid samples. Use: samples 3")
                    continue
            
            if not prompt:
                continue
            
            print(f"\nGenerating {generation_kwargs.get('num_samples', 1)} sample(s)...")
            print("-" * 60)
            
            # Generate multiple samples
            for i in range(generation_kwargs.get('num_samples', 1)):
                generated_text = generate_text(
                    model, tokenizer, prompt, device,
                    max_length=generation_kwargs.get('max_length', 100),
                    temperature=generation_kwargs.get('temperature', 0.8),
                    top_k=generation_kwargs.get('top_k', 50),
                    top_p=generation_kwargs.get('top_p', 0.9),
                    do_sample=True
                )
                
                print(f"\nSample {i+1}:")
                print(f"'{generated_text}'")
            
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    """Main generation function."""
    args = parse_args()
    
    # Setup logging
    setup_logging("INFO")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting text generation...")
    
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
    
    # Move to device
    device = get_device(config.device)
    model.to(device)
    
    logger.info(f"Model loaded on device: {device}")
    
    # Generation parameters
    generation_kwargs = {
        'max_length': args.max_length,
        'temperature': args.temperature,
        'top_k': args.top_k,
        'top_p': args.top_p,
        'do_sample': True,
        'num_samples': args.num_samples
    }
    
    if args.interactive:
        # Interactive mode
        interactive_mode(model, tokenizer, device, generation_kwargs)
    else:
        # Single generation mode
        print("=" * 60)
        print("Text Generation")
        print("=" * 60)
        print(f"Prompt: '{args.prompt}'")
        print(f"Parameters: temp={args.temperature}, top_k={args.top_k}, top_p={args.top_p}")
        print("-" * 60)
        
        for i in range(args.num_samples):
            generated_text = generate_text(
                model, tokenizer, args.prompt, device,
                max_length=args.max_length,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                do_sample=True
            )
            
            print(f"\nSample {i+1}:")
            print(f"'{generated_text}'")
        
        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
