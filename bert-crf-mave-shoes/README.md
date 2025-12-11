# BERT-CRF for MAVE Shoes Attribute Extraction

Implementation of BERT-CRF for product attribute extraction on MAVE shoes dataset, with synthetic data augmentation to address class imbalance.

## Overview

This project applies BERT-CRF to extract structured attributes from e-commerce product descriptions in the MAVE shoes dataset. The key challenge is severe class imbalance, where rare attributes like "Baby Department" and "Dance Shoe Style" have 100-1000x fewer training examples than common attributes like "Silhouette" or "Brand".

To address this, we developed a synthetic data generation approach using GPT-4 with context-aware few-shot prompting, generating 500 synthetic examples each for the two rarest attributes.

## Problem Statement

E-commerce product catalogs contain structured attribute information (brand, color, style, department) that enable effective search and recommendation. However, extracting these attributes from product descriptions faces significant challenges:

1. Severe class imbalance: Common attributes appear in 10,000+ samples, while rare attributes have fewer than 300 examples
2. Product descriptions are unstructured and ambiguous
3. Standard sequence labeling models perform poorly on underrepresented classes

## Methodology

### 1. Data Preparation

Extract shoes subset from full MAVE dataset:
- Filter for products in "Shoes" category
- Create downsampled version (mave_shoes_small) for manageable training
- Split into train/dev/test sets

Dataset statistics:
- Training: 73,613 samples
- Development: 9,201 samples
- Test: 9,202 samples
- Attributes: 47 distinct types (Brand, Color, Silhouette, Heel Height, etc.)

### 2. Baseline Training

Train BERT-CRF on mave_shoes_small without augmentation:

```bash
python train.py \
  --train_file data/mave_shoes_small/train.jsonl \
  --dev_file data/mave_shoes_small/dev.jsonl \
  --model_name bert-base-uncased \
  --batch_size 32 \
  --epochs 5 \
  --lr 1e-5 \
  --max_length 128 \
  --save_dir ckpt_mave_baseline \
  --device auto
```

### 3. Synthetic Data Generation

Generate synthetic examples for rare attributes using GPT-4:

**Approach:**
1. Analyze co-occurrence patterns: Identify top 3 attributes that frequently appear with each rare attribute
2. Context-aware few-shot prompting: Provide GPT-4 with target attribute, top 3 co-occurring attributes, and 5 real labeled examples
3. Generate 500 synthetic samples each for Baby Department and Dance Shoe Style

**Set environment variable:**
```bash
export OPENAI_API_KEY="your-api-key-here"
```

**Run generation:**
```bash
python generate_synthetic.py
```

This generates synthetic training examples that preserve realistic multi-attribute relationships found in real e-commerce data.

See [SYNTHETIC_DATA_README.md](SYNTHETIC_DATA_README.md) for detailed methodology.

### 4. Merge Datasets

Merge synthetic data with original training set:

```bash
python merge_synthetic.py
```

Creates augmented dataset:
- Original: 73,613 samples
- Synthetic: 1,000 samples (500 Baby Department + 500 Dance Shoe Style)
- Total: 74,613 samples

Output: `data/mave_shoes_small_finetune/train.jsonl`

### 5. Fine-tuning

Fine-tune the baseline model on augmented dataset:

```bash
python finetune.py \
  --checkpoint ckpt_mave_baseline/bert_crf.pt \
  --train_file data/mave_shoes_small_finetune/train.jsonl \
  --dev_file data/mave_shoes_small_finetune/dev.jsonl \
  --epochs 1 \
  --lr 5e-6 \
  --save_dir ckpt_mave_finetuned
```

Note: Use 1 epoch with low learning rate (5e-6) to avoid overfitting to synthetic patterns.

### 6. Evaluation

Evaluate both baseline and fine-tuned models:

```bash
# Baseline
python evaluate.py \
  --checkpoint ckpt_mave_baseline/bert_crf.pt \
  --data_file data/mave_shoes_small/test.jsonl \
  --batch_size 32

# Fine-tuned
python evaluate.py \
  --checkpoint ckpt_mave_finetuned/bert_crf.pt \
  --data_file data/mave_shoes_small/test.jsonl \
  --batch_size 32
```

## File Descriptions

### Core Model
- `model.py` - BERT-CRF model with word-level CRF layer
- `crf.py` - Linear-chain CRF with BIO tagging constraints
- `dataset.py` - JSONL data loader for sequence labeling

### Training Scripts
- `train.py` - Train baseline BERT-CRF model
- `finetune.py` - Fine-tune pre-trained model on augmented data
- `evaluate.py` - Evaluate model with entity-level metrics
- `predict.py` - Inference on new text

### Data Processing
- `validate_dataset.py` - Validate JSONL format and label consistency
- `count_mave_attributes.py` - Analyze attribute distribution in dataset

### Synthetic Data Generation
- `generate_synthetic.py` - Generate synthetic examples using GPT-4
- `merge_synthetic.py` - Merge synthetic samples with original training data

### Data
- `data/mave_shoes_small/` - Baseline dataset (73,613 train samples)
- `data/mave_shoes_small_finetune/` - Augmented dataset (74,613 train samples)

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```