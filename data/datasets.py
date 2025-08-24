"""
Dataset handling for the Small Language Model.
Includes data downloading, preprocessing, and dataset creation.
"""

import os
import json
import gzip
import requests
import wikipedia
from typing import List, Dict, Iterator, Optional, Tuple
from pathlib import Path
import pandas as pd
from datasets import Dataset, load_dataset
from tqdm import tqdm
import re
import logging

logger = logging.getLogger(__name__)


class TextDataCollector:
    """Collects text data from various sources."""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def download_wikipedia_sample(self, num_articles: int = 10000, language: str = "en") -> str:
        """Download a sample of Wikipedia articles."""
        output_file = self.data_dir / f"wikipedia_{language}_{num_articles}.jsonl"
        
        if output_file.exists():
            logger.info(f"Wikipedia data already exists at {output_file}")
            return str(output_file)
        
        logger.info(f"Downloading {num_articles} Wikipedia articles...")
        
        # Set Wikipedia language
        wikipedia.set_lang(language)
        
        articles = []
        failed_count = 0
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i in tqdm(range(num_articles), desc="Downloading Wikipedia articles"):
                try:
                    # Get random article
                    title = wikipedia.random()
                    page = wikipedia.page(title)
                    
                    article_data = {
                        "title": page.title,
                        "content": page.content,
                        "url": page.url,
                        "source": "wikipedia"
                    }
                    
                    # Write to JSONL file
                    f.write(json.dumps(article_data, ensure_ascii=False) + '\n')
                    
                except Exception as e:
                    failed_count += 1
                    if failed_count > num_articles * 0.1:  # Stop if too many failures
                        logger.warning(f"Too many failures ({failed_count}), stopping download")
                        break
                    continue
        
        logger.info(f"Downloaded Wikipedia data to {output_file}")
        return str(output_file)
    
    def download_openwebtext_sample(self, num_samples: int = 50000) -> str:
        """Download OpenWebText dataset sample using HuggingFace datasets."""
        output_file = self.data_dir / f"openwebtext_{num_samples}.jsonl"
        
        if output_file.exists():
            logger.info(f"OpenWebText data already exists at {output_file}")
            return str(output_file)
        
        logger.info(f"Downloading OpenWebText sample ({num_samples} samples)...")
        
        try:
            # Load dataset from HuggingFace
            dataset = load_dataset("openwebtext", split="train", streaming=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                for i, example in enumerate(tqdm(dataset.take(num_samples), 
                                                desc="Downloading OpenWebText", 
                                                total=num_samples)):
                    article_data = {
                        "content": example["text"],
                        "source": "openwebtext"
                    }
                    f.write(json.dumps(article_data, ensure_ascii=False) + '\n')
                    
                    if i >= num_samples - 1:
                        break
            
            logger.info(f"Downloaded OpenWebText data to {output_file}")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Failed to download OpenWebText: {e}")
            # Create empty file to avoid repeated attempts
            output_file.touch()
            return str(output_file)
    
    def download_bookcorpus_sample(self, num_samples: int = 10000) -> str:
        """Download BookCorpus dataset sample."""
        output_file = self.data_dir / f"bookcorpus_{num_samples}.jsonl"
        
        if output_file.exists():
            logger.info(f"BookCorpus data already exists at {output_file}")
            return str(output_file)
        
        logger.info(f"Downloading BookCorpus sample ({num_samples} samples)...")
        
        try:
            # Load dataset from HuggingFace
            dataset = load_dataset("bookcorpus", split="train", streaming=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                for i, example in enumerate(tqdm(dataset.take(num_samples), 
                                                desc="Downloading BookCorpus", 
                                                total=num_samples)):
                    article_data = {
                        "content": example["text"],
                        "source": "bookcorpus"
                    }
                    f.write(json.dumps(article_data, ensure_ascii=False) + '\n')
                    
                    if i >= num_samples - 1:
                        break
            
            logger.info(f"Downloaded BookCorpus data to {output_file}")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"Failed to download BookCorpus: {e}")
            # Create empty file to avoid repeated attempts
            output_file.touch()
            return str(output_file)


class TextPreprocessor:
    """Preprocesses text data for training."""
    
    def __init__(self, min_length: int = 50, max_length: int = 10000):
        self.min_length = min_length
        self.max_length = max_length
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        if not text or not isinstance(text, str):
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove very long sequences of repeated characters
        text = re.sub(r'(.)\1{10,}', r'\1\1\1', text)
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Clean up extra spaces
        text = text.strip()
        
        return text
    
    def is_valid_text(self, text: str) -> bool:
        """Check if text meets quality criteria."""
        if not text or len(text) < self.min_length:
            return False
        
        if len(text) > self.max_length:
            return False
        
        # Check for minimum word count
        words = text.split()
        if len(words) < 10:
            return False
        
        # Check for reasonable character diversity
        unique_chars = len(set(text.lower()))
        if unique_chars < 10:
            return False
        
        return True
    
    def process_file(self, input_file: str, output_file: str) -> int:
        """Process a JSONL file and save cleaned version."""
        processed_count = 0
        
        with open(input_file, 'r', encoding='utf-8') as infile, \
             open(output_file, 'w', encoding='utf-8') as outfile:
            
            for line in tqdm(infile, desc=f"Processing {Path(input_file).name}"):
                try:
                    data = json.loads(line.strip())
                    content = data.get('content', '')
                    
                    # Clean the text
                    cleaned_content = self.clean_text(content)
                    
                    # Check if valid
                    if self.is_valid_text(cleaned_content):
                        data['content'] = cleaned_content
                        outfile.write(json.dumps(data, ensure_ascii=False) + '\n')
                        processed_count += 1
                
                except json.JSONDecodeError:
                    continue
                except Exception as e:
                    logger.warning(f"Error processing line: {e}")
                    continue
        
        return processed_count


class SLMDataset:
    """Dataset class for the Small Language Model."""
    
    def __init__(self, data_files: List[str], tokenizer, max_length: int = 512):
        self.data_files = data_files
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.texts = []
        
        self._load_data()
    
    def _load_data(self):
        """Load and combine data from all files."""
        logger.info("Loading dataset...")
        
        for file_path in self.data_files:
            if not os.path.exists(file_path):
                logger.warning(f"File not found: {file_path}")
                continue
            
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in tqdm(f, desc=f"Loading {Path(file_path).name}"):
                    try:
                        data = json.loads(line.strip())
                        content = data.get('content', '')
                        if content:
                            self.texts.append(content)
                    except json.JSONDecodeError:
                        continue
        
        logger.info(f"Loaded {len(self.texts)} texts")
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize the text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze()  # For language modeling
        }
    
    def get_train_val_split(self, val_ratio: float = 0.1) -> Tuple['SLMDataset', 'SLMDataset']:
        """Split dataset into train and validation sets."""
        split_idx = int(len(self.texts) * (1 - val_ratio))
        
        train_texts = self.texts[:split_idx]
        val_texts = self.texts[split_idx:]
        
        train_dataset = SLMDataset.__new__(SLMDataset)
        train_dataset.tokenizer = self.tokenizer
        train_dataset.max_length = self.max_length
        train_dataset.texts = train_texts
        
        val_dataset = SLMDataset.__new__(SLMDataset)
        val_dataset.tokenizer = self.tokenizer
        val_dataset.max_length = self.max_length
        val_dataset.texts = val_texts
        
        return train_dataset, val_dataset


def create_dataset(data_sources: List[str], data_dir: str = "data") -> Tuple[List[str], List[str]]:
    """Create dataset by downloading and preprocessing data."""
    raw_dir = Path(data_dir) / "raw"
    processed_dir = Path(data_dir) / "processed"
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    collector = TextDataCollector(str(raw_dir))
    preprocessor = TextPreprocessor()
    
    raw_files = []
    processed_files = []
    
    # Download data from each source
    for source in data_sources:
        logger.info(f"Processing data source: {source}")
        
        if source == "wikipedia":
            raw_file = collector.download_wikipedia_sample(num_articles=5000)
        elif source == "openwebtext":
            raw_file = collector.download_openwebtext_sample(num_samples=10000)
        elif source == "bookcorpus":
            raw_file = collector.download_bookcorpus_sample(num_samples=5000)
        else:
            logger.warning(f"Unknown data source: {source}")
            continue
        
        if os.path.getsize(raw_file) > 0:  # Check if file has content
            raw_files.append(raw_file)
            
            # Process the raw file
            processed_file = processed_dir / f"processed_{Path(raw_file).name}"
            count = preprocessor.process_file(raw_file, str(processed_file))
            
            if count > 0:
                processed_files.append(str(processed_file))
                logger.info(f"Processed {count} texts from {source}")
            else:
                logger.warning(f"No valid texts found in {source}")
    
    return raw_files, processed_files


if __name__ == "__main__":
    # Test the dataset creation
    logging.basicConfig(level=logging.INFO)
    
    data_sources = ["wikipedia"]  # Start with just Wikipedia for testing
    raw_files, processed_files = create_dataset(data_sources)
    
    print(f"Raw files: {raw_files}")
    print(f"Processed files: {processed_files}")
