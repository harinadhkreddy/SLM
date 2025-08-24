"""
Data download script for the Small Language Model.
Downloads and preprocesses data from various sources.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from utils import setup_logging
from data.datasets import create_dataset


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Download data for Small Language Model")
    
    parser.add_argument(
        "--data-sources",
        nargs="+",
        default=["wikipedia"],
        choices=["wikipedia", "openwebtext", "bookcorpus"],
        help="Data sources to download"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Directory to save data"
    )
    
    parser.add_argument(
        "--wikipedia-articles",
        type=int,
        default=5000,
        help="Number of Wikipedia articles to download"
    )
    
    parser.add_argument(
        "--openwebtext-samples",
        type=int,
        default=10000,
        help="Number of OpenWebText samples to download"
    )
    
    parser.add_argument(
        "--bookcorpus-samples",
        type=int,
        default=5000,
        help="Number of BookCorpus samples to download"
    )
    
    return parser.parse_args()


def main():
    """Main download function."""
    args = parse_args()
    
    # Setup logging
    setup_logging("INFO")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting data download...")
    logger.info(f"Data sources: {args.data_sources}")
    logger.info(f"Data directory: {args.data_dir}")
    
    # Create data directory
    os.makedirs(args.data_dir, exist_ok=True)
    
    try:
        # Download and process data
        raw_files, processed_files = create_dataset(
            args.data_sources,
            args.data_dir
        )
        
        logger.info("Data download completed successfully!")
        logger.info(f"Raw files: {len(raw_files)}")
        logger.info(f"Processed files: {len(processed_files)}")
        
        # Print file information
        print("\n" + "=" * 60)
        print("DATA DOWNLOAD SUMMARY")
        print("=" * 60)
        
        print(f"Data sources: {', '.join(args.data_sources)}")
        print(f"Data directory: {args.data_dir}")
        
        print(f"\nRaw files ({len(raw_files)}):")
        for file_path in raw_files:
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  - {file_path} ({file_size:.1f} MB)")
        
        print(f"\nProcessed files ({len(processed_files)}):")
        for file_path in processed_files:
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  - {file_path} ({file_size:.1f} MB)")
        
        print("\n" + "=" * 60)
        
    except Exception as e:
        logger.error(f"Data download failed: {e}")
        raise


if __name__ == "__main__":
    main()
