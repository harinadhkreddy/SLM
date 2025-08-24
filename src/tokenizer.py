"""
Custom tokenizer implementation for the Small Language Model.
Implements Byte-Pair Encoding (BPE) tokenization.
"""

import json
import re
import os
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter
from pathlib import Path
import pickle
import logging

logger = logging.getLogger(__name__)


class BPETokenizer:
    """Byte-Pair Encoding tokenizer implementation."""
    
    def __init__(self, vocab_size: int = 32000):
        self.vocab_size = vocab_size
        self.word_freqs = defaultdict(int)
        self.vocab = {}
        self.merges = []
        self.inverse_vocab = {}
        
        # Special tokens
        self.special_tokens = {
            '<pad>': 0,
            '<unk>': 1,
            '<bos>': 2,  # Beginning of sequence
            '<eos>': 3,  # End of sequence
        }
        
        # Initialize vocab with special tokens
        self.vocab.update(self.special_tokens)
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        # Token patterns for pre-tokenization
        self.pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            re.IGNORECASE
        )
    
    def pre_tokenize(self, text: str) -> List[str]:
        """Pre-tokenize text into words/tokens."""
        # Simple whitespace tokenization for now
        # In practice, you might want more sophisticated pre-tokenization
        words = text.split()
        return words
    
    def get_word_tokens(self, word: str) -> List[str]:
        """Convert word to character tokens."""
        return list(word) + ['</w>']  # End of word marker
    
    def get_pairs(self, word_tokens: List[str]) -> Set[Tuple[str, str]]:
        """Get all adjacent pairs in word tokens."""
        pairs = set()
        prev_char = word_tokens[0]
        for char in word_tokens[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs
    
    def train(self, texts: List[str], min_frequency: int = 2):
        """Train the BPE tokenizer on a corpus of texts."""
        logger.info("Training BPE tokenizer...")
        
        # Count word frequencies
        for text in texts:
            words = self.pre_tokenize(text.lower())
            for word in words:
                self.word_freqs[word] += 1
        
        # Filter out low-frequency words
        self.word_freqs = {word: freq for word, freq in self.word_freqs.items() 
                          if freq >= min_frequency}
        
        logger.info(f"Vocabulary size after filtering: {len(self.word_freqs)}")
        
        # Initialize vocabulary with characters
        vocab = set()
        word_splits = {}
        
        for word, freq in self.word_freqs.items():
            word_tokens = self.get_word_tokens(word)
            word_splits[word] = word_tokens
            for token in word_tokens:
                vocab.add(token)
        
        # Add characters to vocabulary
        vocab_list = list(vocab)
        for i, token in enumerate(vocab_list):
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        
        # Learn merges
        num_merges = self.vocab_size - len(self.vocab)
        
        for i in range(num_merges):
            if i % 1000 == 0:
                logger.info(f"Learning merge {i}/{num_merges}")
            
            # Count all pairs
            pairs = defaultdict(int)
            for word, word_tokens in word_splits.items():
                word_pairs = self.get_pairs(word_tokens)
                for pair in word_pairs:
                    pairs[pair] += self.word_freqs[word]
            
            if not pairs:
                break
            
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            
            # Merge the best pair
            new_token = best_pair[0] + best_pair[1]
            self.vocab[new_token] = len(self.vocab)
            self.merges.append(best_pair)
            
            # Update word splits
            new_word_splits = {}
            for word, word_tokens in word_splits.items():
                new_word_tokens = []
                i = 0
                while i < len(word_tokens):
                    if (i < len(word_tokens) - 1 and 
                        word_tokens[i] == best_pair[0] and 
                        word_tokens[i + 1] == best_pair[1]):
                        new_word_tokens.append(new_token)
                        i += 2
                    else:
                        new_word_tokens.append(word_tokens[i])
                        i += 1
                new_word_splits[word] = new_word_tokens
            
            word_splits = new_word_splits
        
        # Update inverse vocabulary
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        logger.info(f"Training complete. Final vocabulary size: {len(self.vocab)}")
        logger.info(f"Number of merges learned: {len(self.merges)}")
    
    def encode_word(self, word: str) -> List[str]:
        """Encode a single word using learned BPE."""
        word_tokens = self.get_word_tokens(word.lower())
        
        # Apply merges
        for merge in self.merges:
            new_word_tokens = []
            i = 0
            while i < len(word_tokens):
                if (i < len(word_tokens) - 1 and 
                    word_tokens[i] == merge[0] and 
                    word_tokens[i + 1] == merge[1]):
                    new_word_tokens.append(merge[0] + merge[1])
                    i += 2
                else:
                    new_word_tokens.append(word_tokens[i])
                    i += 1
            word_tokens = new_word_tokens
        
        return word_tokens
    
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Encode text to token IDs."""
        words = self.pre_tokenize(text)
        token_ids = []
        
        if add_special_tokens:
            token_ids.append(self.special_tokens['<bos>'])
        
        for word in words:
            word_tokens = self.encode_word(word)
            for token in word_tokens:
                if token in self.vocab:
                    token_ids.append(self.vocab[token])
                else:
                    token_ids.append(self.special_tokens['<unk>'])
        
        if add_special_tokens:
            token_ids.append(self.special_tokens['<eos>'])
        
        return token_ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to text."""
        tokens = []
        
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                
                if skip_special_tokens and token in self.special_tokens:
                    continue
                
                tokens.append(token)
        
        # Join tokens and clean up
        text = ''.join(tokens)
        text = text.replace('</w>', ' ')
        text = text.strip()
        
        return text
    
    def __call__(self, text: str, truncation: bool = True, padding: str = 'max_length', 
                 max_length: int = 512, return_tensors: str = None) -> Dict:
        """Tokenize text (compatible with HuggingFace interface)."""
        token_ids = self.encode(text)
        
        # Handle truncation
        if truncation and len(token_ids) > max_length:
            token_ids = token_ids[:max_length]
        
        # Handle padding
        attention_mask = [1] * len(token_ids)
        
        if padding == 'max_length':
            pad_length = max_length - len(token_ids)
            if pad_length > 0:
                token_ids.extend([self.special_tokens['<pad>']] * pad_length)
                attention_mask.extend([0] * pad_length)
        
        result = {
            'input_ids': token_ids,
            'attention_mask': attention_mask
        }
        
        # Convert to tensors if requested
        if return_tensors == 'pt':
            import torch
            result['input_ids'] = torch.tensor([result['input_ids']])
            result['attention_mask'] = torch.tensor([result['attention_mask']])
        
        return result
    
    def save(self, save_directory: str):
        """Save tokenizer to directory."""
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        vocab_file = save_path / "vocab.json"
        with open(vocab_file, 'w', encoding='utf-8') as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        
        # Save merges
        merges_file = save_path / "merges.txt"
        with open(merges_file, 'w', encoding='utf-8') as f:
            for merge in self.merges:
                f.write(f"{merge[0]} {merge[1]}\n")
        
        # Save tokenizer config
        config = {
            'vocab_size': self.vocab_size,
            'special_tokens': self.special_tokens
        }
        config_file = save_path / "tokenizer_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Tokenizer saved to {save_directory}")
    
    @classmethod
    def load(cls, load_directory: str) -> 'BPETokenizer':
        """Load tokenizer from directory."""
        load_path = Path(load_directory)
        
        # Load config
        config_file = load_path / "tokenizer_config.json"
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        # Create tokenizer instance
        tokenizer = cls(vocab_size=config['vocab_size'])
        tokenizer.special_tokens = config['special_tokens']
        
        # Load vocabulary
        vocab_file = load_path / "vocab.json"
        with open(vocab_file, 'r', encoding='utf-8') as f:
            tokenizer.vocab = json.load(f)
        
        # Load merges
        merges_file = load_path / "merges.txt"
        tokenizer.merges = []
        with open(merges_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split()
                    if len(parts) == 2:
                        tokenizer.merges.append((parts[0], parts[1]))
        
        # Update inverse vocabulary
        tokenizer.inverse_vocab = {v: k for k, v in tokenizer.vocab.items()}
        
        logger.info(f"Tokenizer loaded from {load_directory}")
        return tokenizer
    
    @property
    def vocab_size_actual(self) -> int:
        """Get actual vocabulary size."""
        return len(self.vocab)
    
    def get_vocab(self) -> Dict[str, int]:
        """Get vocabulary dictionary."""
        return self.vocab.copy()


def train_tokenizer(texts: List[str], vocab_size: int = 32000, 
                   save_path: Optional[str] = None) -> BPETokenizer:
    """Train a BPE tokenizer on texts."""
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    tokenizer.train(texts)
    
    if save_path:
        tokenizer.save(save_path)
    
    return tokenizer


if __name__ == "__main__":
    # Test the tokenizer
    sample_texts = [
        "Hello world! This is a test.",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is fascinating.",
        "Natural language processing with transformers."
    ]
    
    # Train tokenizer
    tokenizer = train_tokenizer(sample_texts, vocab_size=1000)
    
    # Test encoding/decoding
    test_text = "Hello world!"
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    
    print(f"Original: {test_text}")
    print(f"Encoded: {encoded}")
    print(f"Decoded: {decoded}")
    print(f"Vocabulary size: {tokenizer.vocab_size_actual}")
