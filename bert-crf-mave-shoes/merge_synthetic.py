"""
Simple script to merge existing synthetic data with real training data.
"""
import json
import random
import shutil
from pathlib import Path

# File paths
SYNTHETIC_FILE = 'data/synthetic/train.jsonl'
REAL_TRAIN = 'data/mave_shoes_small/train.jsonl'
OUTPUT_DIR = 'data/mave_shoes_small_finetune'
OUTPUT_TRAIN = f'{OUTPUT_DIR}/train.jsonl'

print("="*80)
print("MERGING SYNTHETIC + REAL TRAINING DATA")
print("="*80)

# Load synthetic data
print(f"\nLoading synthetic data from {SYNTHETIC_FILE}...")
synthetic_samples = []
with open(SYNTHETIC_FILE, 'r') as f:
    for line in f:
        if line.strip():
            synthetic_samples.append(json.loads(line))
print(f"  ✓ Loaded {len(synthetic_samples):,} synthetic samples")

# Load real training data
print(f"\nLoading real training data from {REAL_TRAIN}...")
real_samples = []
with open(REAL_TRAIN, 'r') as f:
    for line in f:
        if line.strip():
            real_samples.append(json.loads(line))
print(f"  ✓ Loaded {len(real_samples):,} real samples")

# Merge and shuffle
print(f"\nMerging and shuffling...")
merged_samples = real_samples + synthetic_samples
random.seed(42)
random.shuffle(merged_samples)

synthetic_pct = 100 * len(synthetic_samples) / len(merged_samples)
print(f"  ✓ Total: {len(merged_samples):,} samples")
print(f"  ✓ Synthetic: {synthetic_pct:.2f}%")

# Save merged training data
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
print(f"\nSaving merged data to {OUTPUT_TRAIN}...")
with open(OUTPUT_TRAIN, 'w') as f:
    for sample in merged_samples:
        f.write(json.dumps(sample) + '\n')
print(f"  ✓ Saved!")

# Copy dev and test sets unchanged
print(f"\nCopying dev/test sets...")
for split in ['dev.jsonl', 'test.jsonl']:
    src = f'data/mave_shoes_small/{split}'
    dst = f'{OUTPUT_DIR}/{split}'
    shutil.copy2(src, dst)
    print(f"  ✓ Copied {split}")

print(f"\n{'='*80}")
print("DONE!")
print("="*80)
print(f"\nFine-tuning dataset ready at: {OUTPUT_DIR}/")
print(f"  - train.jsonl: {len(merged_samples):,} samples (real + synthetic)")
print(f"  - dev.jsonl: (unchanged)")
print(f"  - test.jsonl: (unchanged)")

print(f"\nNext step: Fine-tune for 1 more epoch")
print(f"\npython3 finetune.py \\")
print(f"  --checkpoint ckpt_shoes_small/bert_crf.pt \\")
print(f"  --train_file {OUTPUT_TRAIN} \\")
print(f"  --dev_file {OUTPUT_DIR}/dev.jsonl \\")
print(f"  --epochs 1 \\")
print(f"  --lr 5e-6 \\")
print(f"  --save_dir ckpt_augmented")
