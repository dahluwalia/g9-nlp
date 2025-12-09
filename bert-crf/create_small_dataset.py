#!/usr/bin/env python3
"""
Create a smaller subset of the dataset for quick testing/debugging.
Samples a percentage of examples from train/dev/test files while preserving the split.
"""
import argparse
import json
import random
import os
from pathlib import Path


def sample_file(input_file: str, output_file: str, fraction: float, seed: int = 42):
    """
    Sample a fraction of lines from a JSONL file.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        fraction: Fraction of lines to sample (0.0 to 1.0)
        seed: Random seed for reproducibility
    """
    # Read all lines
    lines = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                lines.append(line)
    
    total_lines = len(lines)
    num_samples = max(1, int(total_lines * fraction))
    
    # Sample lines
    random.seed(seed)
    sampled_lines = random.sample(lines, num_samples)
    
    # Write sampled lines
    os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for line in sampled_lines:
            f.write(line)
    
    print(f"  {os.path.basename(input_file)}: {total_lines} -> {num_samples} examples ({fraction*100:.1f}%)")
    return num_samples


def main():
    parser = argparse.ArgumentParser(description="Create a smaller subset of the dataset")
    parser.add_argument("--data_dir", required=True, help="Directory containing train/dev/test JSONL files")
    parser.add_argument("--data_name", required=True, help="Base name (e.g., 'mave_positives_labels_tokens')")
    parser.add_argument("--output_dir", required=True, help="Output directory for smaller dataset")
    parser.add_argument("--fraction", type=float, default=0.01, help="Fraction to sample (default: 0.01 = 1%%)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    
    args = parser.parse_args()
    
    # File paths
    train_file = os.path.join(args.data_dir, f"{args.data_name}_train.jsonl")
    dev_file = os.path.join(args.data_dir, f"{args.data_name}_dev.jsonl")
    test_file = os.path.join(args.data_dir, f"{args.data_name}_test.jsonl")
    
    # Check files exist
    for f in [train_file, dev_file, test_file]:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Creating {args.fraction*100:.1f}% subset of dataset...")
    print(f"Input directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Random seed: {args.seed}")
    print()
    
    # Sample each file
    train_samples = sample_file(
        train_file,
        os.path.join(args.output_dir, f"{args.data_name}_train.jsonl"),
        args.fraction,
        args.seed
    )
    
    dev_samples = sample_file(
        dev_file,
        os.path.join(args.output_dir, f"{args.data_name}_dev.jsonl"),
        args.fraction,
        args.seed + 1  # Different seed for dev to ensure different samples
    )
    
    test_samples = sample_file(
        test_file,
        os.path.join(args.output_dir, f"{args.data_name}_test.jsonl"),
        args.fraction,
        args.seed + 2  # Different seed for test
    )
    
    print()
    print(f"✓ Created subset dataset:")
    print(f"  Train: {train_samples} examples")
    print(f"  Dev: {dev_samples} examples")
    print(f"  Test: {test_samples} examples")
    print(f"  Total: {train_samples + dev_samples + test_samples} examples")
    print(f"\nOutput directory: {args.output_dir}")


if __name__ == "__main__":
    main()

