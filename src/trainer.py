"""
Training pipeline for the Small Language Model.
Handles model training, validation, and checkpointing.
"""

import os
import time
import math
from typing import Dict, Optional, Tuple, Any
from pathlib import Path
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import wandb

from .model import SmallLanguageModel
from .utils import set_seed, get_device, save_checkpoint, load_checkpoint

logger = logging.getLogger(__name__)


class SLMTrainer:
    """Trainer class for the Small Language Model."""
    
    def __init__(self, model: SmallLanguageModel, config, tokenizer=None):
        self.model = model
        self.config = config
        self.tokenizer = tokenizer
        
        # Set device
        self.device = get_device(config.device)
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize learning rate scheduler
        self.scheduler = None
        
        # Mixed precision training
        self.scaler = GradScaler() if config.training.use_amp else None
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float('inf')
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        
        # Initialize wandb if enabled
        if config.use_wandb:
            self._init_wandb()
    
    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer with weight decay."""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if any(nd in name for nd in ['bias', 'LayerNorm', 'layer_norm']):
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
        
        optimizer_params = [
            {'params': decay_params, 'weight_decay': self.config.training.weight_decay},
            {'params': no_decay_params, 'weight_decay': 0.0}
        ]
        
        if self.config.training.optimizer.lower() == 'adamw':
            optimizer = AdamW(
                optimizer_params,
                lr=self.config.training.learning_rate,
                betas=(self.config.training.beta1, self.config.training.beta2),
                eps=self.config.training.eps
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.config.training.optimizer}")
        
        return optimizer
    
    def _create_scheduler(self, num_training_steps: int):
        """Create learning rate scheduler."""
        if self.config.training.lr_scheduler.lower() == 'cosine':
            # Warmup + Cosine annealing
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                total_iters=self.config.training.warmup_steps
            )
            
            cosine_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=num_training_steps - self.config.training.warmup_steps,
                eta_min=self.config.training.learning_rate * self.config.training.min_lr_ratio
            )
            
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[self.config.training.warmup_steps]
            )
        else:
            raise ValueError(f"Unsupported scheduler: {self.config.training.lr_scheduler}")
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        wandb.init(
            project=self.config.wandb_project,
            config={
                'model': self.config.model.__dict__,
                'training': self.config.training.__dict__,
                'data': self.config.data.__dict__
            }
        )
        wandb.watch(self.model, log='all', log_freq=1000)
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform a single training step."""
        self.model.train()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(self.device)
        attention_mask = batch['attention_mask'].to(self.device)
        labels = batch['labels'].to(self.device)
        
        # Forward pass with mixed precision
        if self.scaler is not None:
            with autocast():
                outputs = self.model(input_ids, attention_mask, labels)
                loss = outputs['loss']
        else:
            outputs = self.model(input_ids, attention_mask, labels)
            loss = outputs['loss']
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            if self.config.training.max_grad_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.max_grad_norm
                )
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            
            # Gradient clipping
            if self.config.training.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config.training.max_grad_norm
                )
            
            self.optimizer.step()
        
        # Update learning rate
        if self.scheduler is not None:
            self.scheduler.step()
        
        self.optimizer.zero_grad()
        self.global_step += 1
        
        return {
            'loss': loss.item(),
            'learning_rate': self.optimizer.param_groups[0]['lr'],
            'perplexity': math.exp(loss.item())
        }
    
    def validate(self, val_dataloader: DataLoader) -> Dict[str, float]:
        """Validate the model on validation set."""
        self.model.eval()
        
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                if self.scaler is not None:
                    with autocast():
                        outputs = self.model(input_ids, attention_mask, labels)
                        loss = outputs['loss']
                else:
                    outputs = self.model(input_ids, attention_mask, labels)
                    loss = outputs['loss']
                
                # Calculate number of tokens (excluding padding)
                num_tokens = (labels != self.model.pad_token_id).sum().item()
                
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens
        
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
        
        return {
            'val_loss': avg_loss,
            'val_perplexity': perplexity
        }
    
    def save_checkpoint(self, checkpoint_dir: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'global_step': self.global_step,
            'epoch': self.epoch,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_file = checkpoint_path / f"checkpoint_step_{self.global_step}.pt"
        torch.save(checkpoint, checkpoint_file)
        
        # Save best model
        if is_best:
            best_file = checkpoint_path / "best_model.pt"
            torch.save(checkpoint, best_file)
        
        # Save latest checkpoint
        latest_file = checkpoint_path / "latest_checkpoint.pt"
        torch.save(checkpoint, latest_file)
        
        logger.info(f"Checkpoint saved to {checkpoint_file}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if checkpoint['scaler_state_dict'] and self.scaler:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.global_step = checkpoint['global_step']
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def train(self, train_dataloader: DataLoader, val_dataloader: Optional[DataLoader] = None):
        """Main training loop."""
        logger.info("Starting training...")
        
        # Calculate total training steps
        total_steps = len(train_dataloader) * self.config.training.max_epochs
        if self.config.training.max_steps:
            total_steps = min(total_steps, self.config.training.max_steps)
        
        # Create scheduler
        self._create_scheduler(total_steps)
        
        # Training loop
        for epoch in range(self.config.training.max_epochs):
            self.epoch = epoch
            
            logger.info(f"Epoch {epoch + 1}/{self.config.training.max_epochs}")
            
            # Training phase
            epoch_losses = []
            progress_bar = tqdm(train_dataloader, desc=f"Training Epoch {epoch + 1}")
            
            for step, batch in enumerate(progress_bar):
                # Training step
                metrics = self.train_step(batch)
                epoch_losses.append(metrics['loss'])
                
                # Logging
                if self.global_step % self.config.training.log_every == 0:
                    avg_loss = sum(epoch_losses[-100:]) / len(epoch_losses[-100:])
                    
                    log_metrics = {
                        'train_loss': avg_loss,
                        'learning_rate': metrics['learning_rate'],
                        'perplexity': metrics['perplexity'],
                        'epoch': epoch,
                        'step': self.global_step
                    }
                    
                    progress_bar.set_postfix({
                        'loss': f"{avg_loss:.4f}",
                        'ppl': f"{metrics['perplexity']:.2f}",
                        'lr': f"{metrics['learning_rate']:.2e}"
                    })
                    
                    if self.config.use_wandb:
                        wandb.log(log_metrics, step=self.global_step)
                
                # Validation
                if (val_dataloader is not None and 
                    self.global_step % self.config.training.eval_every == 0):
                    
                    val_metrics = self.validate(val_dataloader)
                    
                    logger.info(
                        f"Step {self.global_step}: "
                        f"Val Loss: {val_metrics['val_loss']:.4f}, "
                        f"Val Perplexity: {val_metrics['val_perplexity']:.2f}"
                    )
                    
                    if self.config.use_wandb:
                        wandb.log(val_metrics, step=self.global_step)
                    
                    # Save best model
                    if val_metrics['val_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_loss']
                        self.save_checkpoint(
                            self.config.paths.checkpoints_dir, 
                            is_best=True
                        )
                
                # Save checkpoint
                if self.global_step % self.config.training.save_every == 0:
                    self.save_checkpoint(self.config.paths.checkpoints_dir)
                
                # Check if max steps reached
                if (self.config.training.max_steps and 
                    self.global_step >= self.config.training.max_steps):
                    logger.info(f"Reached maximum steps ({self.config.training.max_steps})")
                    return
            
            # End of epoch validation
            if val_dataloader is not None:
                val_metrics = self.validate(val_dataloader)
                
                logger.info(
                    f"End of Epoch {epoch + 1}: "
                    f"Val Loss: {val_metrics['val_loss']:.4f}, "
                    f"Val Perplexity: {val_metrics['val_perplexity']:.2f}"
                )
                
                if self.config.use_wandb:
                    wandb.log(val_metrics, step=self.global_step)
                
                # Save best model
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                    self.save_checkpoint(
                        self.config.paths.checkpoints_dir, 
                        is_best=True
                    )
        
        logger.info("Training completed!")
        
        # Save final checkpoint
        self.save_checkpoint(self.config.paths.checkpoints_dir)
    
    def generate_sample(self, prompt: str, max_length: int = 100) -> str:
        """Generate a sample text from a prompt."""
        if self.tokenizer is None:
            logger.warning("No tokenizer provided, cannot generate sample")
            return ""
        
        self.model.eval()
        
        # Encode prompt
        inputs = self.tokenizer(prompt, return_tensors='pt')
        input_ids = inputs['input_ids'].to(self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                input_ids,
                max_length=max_length,
                temperature=0.8,
                top_p=0.9,
                do_sample=True,
                eos_token_id=self.tokenizer.special_tokens.get('<eos>', None)
            )
        
        # Decode
        generated_text = self.tokenizer.decode(generated[0].cpu().tolist())
        
        return generated_text


def create_trainer(model: SmallLanguageModel, config, tokenizer=None) -> SLMTrainer:
    """Create a trainer instance."""
    return SLMTrainer(model, config, tokenizer)


if __name__ == "__main__":
    # Test the trainer
    from config import get_config
    from model import create_model
    
    config = get_config("small")
    model = create_model(config)
    trainer = create_trainer(model, config)
    
    print(f"Trainer created with model on device: {trainer.device}")
    print(f"Optimizer: {trainer.optimizer}")
