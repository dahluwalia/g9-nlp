#!/usr/bin/env python3
"""
Helper script to train BERT-CRF on MAVE data.
Splits data into train/dev/test (default: 70/15/15) and runs training.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path


def split_data(input_file: str, train_file: str, dev_file: str, test_file: str = None,
               train_ratio: float = 0.7, dev_ratio: float = 0.15, seed: int = 42):
    """
    Split JSONL file into train/dev/test sets.
    
    Args:
        input_file: Input JSONL file
        train_file: Output train file
        dev_file: Output dev file
        test_file: Output test file (optional, if None then only train/dev split)
        train_ratio: Ratio for training set (default: 0.7)
        dev_ratio: Ratio for dev set (default: 0.15)
        seed: Random seed
    """
    print(f"[Split] Loading data from {input_file}...")
    
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    print(f"[Split] Loaded {len(data)} examples")
    
    # Shuffle with seed
    random.seed(seed)
    random.shuffle(data)
    
    # Calculate split indices
    total = len(data)
    train_end = int(total * train_ratio)
    dev_end = train_end + int(total * dev_ratio)
    
    # Split data
    train_data = data[:train_end]
    dev_data = data[train_end:dev_end]
    
    if test_file:
        test_data = data[dev_end:]
        print(f"[Split] Train: {len(train_data)} examples ({len(train_data)/total*100:.1f}%)")
        print(f"[Split] Dev: {len(dev_data)} examples ({len(dev_data)/total*100:.1f}%)")
        print(f"[Split] Test: {len(test_data)} examples ({len(test_data)/total*100:.1f}%)")
    else:
        # If no test file, put remaining data in dev
        dev_data = data[train_end:]
        print(f"[Split] Train: {len(train_data)} examples ({len(train_data)/total*100:.1f}%)")
        print(f"[Split] Dev: {len(dev_data)} examples ({len(dev_data)/total*100:.1f}%)")
    
    # Write train file
    print(f"[Split] Writing train file to {train_file}...")
    with open(train_file, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Write dev file
    print(f"[Split] Writing dev file to {dev_file}...")
    with open(dev_file, 'w', encoding='utf-8') as f:
        for item in dev_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Write test file if provided
    if test_file:
        print(f"[Split] Writing test file to {test_file}...")
        with open(test_file, 'w', encoding='utf-8') as f:
            for item in test_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"[Split] Done!")


def main():
    parser = argparse.ArgumentParser(
        description="Train BERT-CRF on MAVE data"
    )
    parser.add_argument(
        "--data_file",
        type=str,
        default="../datasets/mave/new-labels/mave_negatives_labels_tokens.jsonl",
        help="Path to input JSONL file"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.7,
        help="Ratio of data for training (default: 0.7)"
    )
    parser.add_argument(
        "--dev_ratio",
        type=float,
        default=0.15,
        help="Ratio of data for dev set (default: 0.15)"
    )
    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Ratio of data for test set (default: 0.15). If 0, no test split is created."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting (default: 42)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="bert-base-uncased",
        help="BERT model name (default: bert-base-uncased)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size (default: 16)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs (default: 10)"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate (default: 5e-5)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Max sequence length (default: 128)"
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="ckpt_mave",
        help="Directory to save model (default: ckpt_mave)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: cuda/mps/cpu/auto (default: auto)"
    )
    parser.add_argument(
        "--no_split",
        action="store_true",
        help="Skip data splitting (use existing train/dev files)"
    )
    parser.add_argument(
        "--train_file",
        type=str,
        default=None,
        help="Path to existing train file (if not splitting)"
    )
    parser.add_argument(
        "--dev_file",
        type=str,
        default=None,
        help="Path to existing dev file (if not splitting)"
    )
    
    args = parser.parse_args()
    
    # Determine train/dev/test files
    data_path = Path(args.data_file)
    if args.no_split:
        if not args.train_file or not args.dev_file:
            print("[Error] --train_file and --dev_file required when --no_split")
            sys.exit(1)
        train_file = args.train_file
        dev_file = args.dev_file
        test_file = None
    else:
        # Create split files in same directory as data
        data_dir = data_path.parent
        train_file = str(data_dir / f"{data_path.stem}_train.jsonl")
        dev_file = str(data_dir / f"{data_path.stem}_dev.jsonl")
        test_file = None
        
        # Create test file if test_ratio > 0
        if args.test_ratio > 0:
            test_file = str(data_dir / f"{data_path.stem}_test.jsonl")
        
        # Split data
        split_data(
            args.data_file,
            train_file,
            dev_file,
            test_file=test_file,
            train_ratio=args.train_ratio,
            dev_ratio=args.dev_ratio,
            seed=args.seed
        )
        
        # Print test file location if created
        if test_file:
            print(f"\n[Split] Test set saved to: {test_file}")
    
    # Build training command
    train_script = Path(__file__).parent / "train.py"
    cmd = [
        sys.executable,
        str(train_script),
        "--train_file", train_file,
        "--dev_file", dev_file,
        "--model_name", args.model_name,
        "--batch_size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max_length", str(args.max_length),
        "--save_dir", args.save_dir,
        "--device", args.device,
    ]
    
    print(f"\n[Train] Running training command...")
    print(f"[Train] Command: {' '.join(cmd)}\n")
    
    # Run training
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    
    if result.returncode == 0:
        print(f"\n[Train] Training completed successfully!")
        print(f"[Train] Model saved to: {args.save_dir}/bert_crf.pt")
    else:
        print(f"\n[Train] Training failed with exit code {result.returncode}")
        sys.exit(result.returncode)


if __name__ == "__main__":
    main()

