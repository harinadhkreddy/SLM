"""
Evaluation metrics and functions for the Small Language Model.
"""

import math
import time
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import logging

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

logger = logging.getLogger(__name__)


class LanguageModelEvaluator:
    """Evaluator for language models."""
    
    def __init__(self, model, tokenizer, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
    
    def calculate_perplexity(self, dataloader: DataLoader) -> float:
        """Calculate perplexity on a dataset."""
        self.model.eval()
        
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Calculating perplexity"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs['loss']
                
                # Count tokens (excluding padding)
                num_tokens = (labels != self.model.pad_token_id).sum().item()
                
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
        
        return perplexity
    
    def calculate_bits_per_byte(self, dataloader: DataLoader) -> float:
        """Calculate bits per byte metric."""
        self.model.eval()
        
        total_loss = 0.0
        total_bytes = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Calculating bits per byte"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs['loss']
                
                # Estimate bytes (rough approximation)
                num_tokens = (labels != self.model.pad_token_id).sum().item()
                num_bytes = num_tokens * 4  # Rough estimate: 4 bytes per token
                
                total_loss += loss.item() * num_tokens
                total_bytes += num_bytes
        
        avg_loss = total_loss / (total_bytes / 4) if total_bytes > 0 else float('inf')
        bits_per_byte = avg_loss / math.log(2)
        
        return bits_per_byte
    
    def evaluate_generation_quality(self, prompts: List[str], 
                                  max_length: int = 100,
                                  num_samples: int = 5) -> Dict[str, Any]:
        """Evaluate generation quality using various metrics."""
        self.model.eval()
        
        results = {
            'repetition_scores': [],
            'diversity_scores': [],
            'coherence_scores': [],
            'generated_texts': []
        }
        
        for prompt in tqdm(prompts, desc="Evaluating generation quality"):
            prompt_results = {
                'prompt': prompt,
                'generations': [],
                'metrics': {}
            }
            
            # Generate multiple samples for each prompt
            for _ in range(num_samples):
                generated_text = self._generate_text(prompt, max_length)
                prompt_results['generations'].append(generated_text)
            
            # Calculate metrics for this prompt
            metrics = self._calculate_generation_metrics(prompt_results['generations'])
            prompt_results['metrics'] = metrics
            
            results['repetition_scores'].append(metrics['repetition_score'])
            results['diversity_scores'].append(metrics['diversity_score'])
            results['coherence_scores'].append(metrics['coherence_score'])
            results['generated_texts'].append(prompt_results)
        
        # Calculate average metrics
        results['avg_repetition_score'] = np.mean(results['repetition_scores'])
        results['avg_diversity_score'] = np.mean(results['diversity_scores'])
        results['avg_coherence_score'] = np.mean(results['coherence_scores'])
        
        return results
    
    def _generate_text(self, prompt: str, max_length: int) -> str:
        """Generate text from a prompt."""
        inputs = self.tokenizer(prompt, return_tensors='pt')
        input_ids = inputs['input_ids'].to(self.device)
        
        with torch.no_grad():
            generated = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=0.8,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.special_tokens.get('<pad>', 0),
                eos_token_id=self.tokenizer.special_tokens.get('<eos>', None)
            )
        
        generated_text = self.tokenizer.decode(generated[0].cpu().tolist())
        return generated_text
    
    def _calculate_generation_metrics(self, generations: List[str]) -> Dict[str, float]:
        """Calculate metrics for a set of generations."""
        metrics = {}
        
        # Repetition score (lower is better)
        repetition_scores = []
        for text in generations:
            words = text.split()
            if len(words) > 1:
                unique_words = len(set(words))
                repetition_score = 1.0 - (unique_words / len(words))
                repetition_scores.append(repetition_score)
        
        metrics['repetition_score'] = np.mean(repetition_scores) if repetition_scores else 0.0
        
        # Diversity score (higher is better)
        all_words = []
        for text in generations:
            all_words.extend(text.split())
        
        if all_words:
            unique_words = len(set(all_words))
            diversity_score = unique_words / len(all_words)
            metrics['diversity_score'] = diversity_score
        else:
            metrics['diversity_score'] = 0.0
        
        # Coherence score (simple length-based heuristic)
        lengths = [len(text.split()) for text in generations]
        avg_length = np.mean(lengths)
        length_std = np.std(lengths)
        
        # Coherence based on consistent length and reasonable length
        coherence_score = min(1.0, avg_length / 50.0) * (1.0 - min(1.0, length_std / avg_length))
        metrics['coherence_score'] = coherence_score
        
        return metrics
    
    def benchmark_inference_speed(self, dataloader: DataLoader, 
                                num_batches: int = 10) -> Dict[str, float]:
        """Benchmark inference speed."""
        self.model.eval()
        
        times = []
        token_counts = []
        
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= num_batches:
                    break
                
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Warm up GPU
                if i == 0:
                    _ = self.model(input_ids, attention_mask)
                
                # Time the forward pass
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                start_time = time.time()
                
                outputs = self.model(input_ids, attention_mask)
                
                torch.cuda.synchronize() if torch.cuda.is_available() else None
                end_time = time.time()
                
                batch_time = end_time - start_time
                num_tokens = (input_ids != self.model.pad_token_id).sum().item()
                
                times.append(batch_time)
                token_counts.append(num_tokens)
        
        avg_time = np.mean(times)
        total_tokens = sum(token_counts)
        tokens_per_second = total_tokens / sum(times)
        
        return {
            'avg_batch_time': avg_time,
            'tokens_per_second': tokens_per_second,
            'batches_per_second': 1.0 / avg_time
        }
    
    def evaluate_next_token_accuracy(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate next token prediction accuracy."""
        self.model.eval()
        
        total_correct = 0
        total_predictions = 0
        top5_correct = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating accuracy"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(input_ids, attention_mask)
                logits = outputs['logits']
                
                # Shift for next token prediction
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                
                # Get predictions
                predictions = torch.argmax(shift_logits, dim=-1)
                top5_predictions = torch.topk(shift_logits, 5, dim=-1).indices
                
                # Calculate accuracy (excluding padding tokens)
                mask = (shift_labels != self.model.pad_token_id)
                
                correct = (predictions == shift_labels) & mask
                total_correct += correct.sum().item()
                
                # Top-5 accuracy
                top5_match = (shift_labels.unsqueeze(-1) == top5_predictions) & mask.unsqueeze(-1)
                top5_correct += top5_match.any(dim=-1).sum().item()
                
                total_predictions += mask.sum().item()
        
        accuracy = total_correct / total_predictions if total_predictions > 0 else 0.0
        top5_accuracy = top5_correct / total_predictions if total_predictions > 0 else 0.0
        
        return {
            'accuracy': accuracy,
            'top5_accuracy': top5_accuracy,
            'total_predictions': total_predictions
        }
    
    def comprehensive_evaluation(self, test_dataloader: DataLoader,
                               generation_prompts: Optional[List[str]] = None) -> Dict[str, Any]:
        """Run comprehensive evaluation."""
        logger.info("Starting comprehensive evaluation...")
        
        results = {}
        
        # Perplexity
        logger.info("Calculating perplexity...")
        results['perplexity'] = self.calculate_perplexity(test_dataloader)
        
        # Bits per byte
        logger.info("Calculating bits per byte...")
        results['bits_per_byte'] = self.calculate_bits_per_byte(test_dataloader)
        
        # Next token accuracy
        logger.info("Evaluating next token accuracy...")
        accuracy_results = self.evaluate_next_token_accuracy(test_dataloader)
        results.update(accuracy_results)
        
        # Inference speed
        logger.info("Benchmarking inference speed...")
        speed_results = self.benchmark_inference_speed(test_dataloader)
        results.update(speed_results)
        
        # Generation quality (if prompts provided)
        if generation_prompts:
            logger.info("Evaluating generation quality...")
            generation_results = self.evaluate_generation_quality(generation_prompts)
            results['generation_quality'] = generation_results
        
        logger.info("Comprehensive evaluation completed!")
        return results


def create_evaluator(model, tokenizer, device: torch.device) -> LanguageModelEvaluator:
    """Create an evaluator instance."""
    return LanguageModelEvaluator(model, tokenizer, device)


def print_evaluation_results(results: Dict[str, Any]):
    """Print evaluation results in a formatted way."""
    print("=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    
    # Core metrics
    if 'perplexity' in results:
        print(f"Perplexity: {results['perplexity']:.2f}")
    
    if 'bits_per_byte' in results:
        print(f"Bits per byte: {results['bits_per_byte']:.3f}")
    
    if 'accuracy' in results:
        print(f"Next token accuracy: {results['accuracy']:.3f}")
    
    if 'top5_accuracy' in results:
        print(f"Top-5 accuracy: {results['top5_accuracy']:.3f}")
    
    # Speed metrics
    if 'tokens_per_second' in results:
        print(f"Tokens per second: {results['tokens_per_second']:.1f}")
    
    if 'avg_batch_time' in results:
        print(f"Average batch time: {results['avg_batch_time']:.3f}s")
    
    # Generation quality
    if 'generation_quality' in results:
        gen_results = results['generation_quality']
        print(f"\nGeneration Quality:")
        print(f"  Average repetition score: {gen_results['avg_repetition_score']:.3f}")
        print(f"  Average diversity score: {gen_results['avg_diversity_score']:.3f}")
        print(f"  Average coherence score: {gen_results['avg_coherence_score']:.3f}")
    
    print("=" * 80)


if __name__ == "__main__":
    # Test evaluation functions
    print("Evaluation module loaded successfully!")
