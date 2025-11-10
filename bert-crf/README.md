# BERT-CRF for Named Entity Recognition

Implementation of BERT-CRF for NER with word-level CRF layer and BIO tagging constraints.

## Key Features

1. **Word-Level CRF**: Operates on word representations, not subword tokens
2. **Clean Masking**: Simple mask based on word sequence lengths
3. **Proper Data Format**: Uses `orig_to_tok_index` to map words to their first subword
4. **BIO Constraints**: Enforces valid BIO tag transitions in the CRF layer

## Files

- `crf.py` - Linear-chain CRF implementation with BIO constraints
- `model.py` - BERT-CRF model (word-level extraction from subwords)
- `dataset.py` - Dataset loader for JSONL format
- `train.py` - Training script
- `evaluate.py` - Evaluation script with P/R/F1 metrics
- `predict.py` - Inference script
- `error_analysis.py` - Error analysis tool

## Data Format

JSONL format with tokens and BIO labels:
```json
{"tokens": ["Steve", "Jobs", "founded", "Apple"], "labels": ["B-PER", "I-PER", "O", "B-ORG"]}
```

## Installation

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
# Train on CoNLL toy dataset
python train.py \
  --train_file data/conll_toy/train.jsonl \
  --dev_file data/conll_toy/dev.jsonl \
  --model_name bert-base-uncased \
  --batch_size 32 \
  --epochs 5 \
  --lr 1e-5 \
  --max_length 128 \
  --save_dir ckpt_conll_toy \
  --device auto

# Train on full CoNLL-2003 dataset
python train.py \
  --train_file data/conll2003/train.jsonl \
  --dev_file data/conll2003/dev.jsonl \
  --model_name bert-base-uncased \
  --batch_size 32 \
  --epochs 5 \
  --lr 1e-5 \
  --max_length 128 \
  --save_dir ckpt_conll_full \
  --device auto
```

### Evaluation

```bash
# Evaluate on dev set
python evaluate.py \
  --checkpoint ckpt_conll_toy/bert_crf.pt \
  --data_file data/conll_toy/dev.jsonl \
  --batch_size 32 \
  --device auto

# Evaluate on test set
python evaluate.py \
  --checkpoint ckpt_conll_full/bert_crf.pt \
  --data_file data/conll2003/test.jsonl \
  --batch_size 32 \
  --device auto
```

### Inference

```bash
python predict.py \
  --checkpoint ckpt_conll_toy/bert_crf.pt \
  --text "Steve Jobs founded Apple in California" \
  --device auto
```

### Error Analysis

```bash
python error_analysis.py \
  --checkpoint ckpt_conll_toy/bert_crf.pt \
  --data_file data/conll_toy/dev.jsonl \
  --output error_analysis.json \
  --device auto
```

## Expected Results

### Training Loss
- **Initial loss (epoch 1)**: ~2-10 per batch, ~0.5-2.0 per token
- **Final loss (epoch 10)**: ~0.1-1.0 per batch, ~0.01-0.3 per token

### Model Performance
- CoNLL2003 toy dataset: ~50-70% F-score after 5 epochs
- Full CoNLL2003: ~80-90% F-score after 5-10 epochs

## Architecture

```
Input: ["Steve", "Jobs", "founded", "Apple"]
         |
         v (BERT tokenizer with is_split_into_words=True)
Subwords: [CLS] steve jobs founded apple [SEP]
         |
         v (BERT encoder)
Subword embeddings: [768, 768, 768, 768, 768, 768]
         |
         v (torch.gather with orig_to_tok_index)
Word embeddings: [768, 768, 768, 768]
         |
         v (Linear projection)
Emissions: [num_labels, num_labels, num_labels, num_labels]
         |
         v (CRF forward-backward)
Labels: [B-PER, I-PER, O, B-ORG]
```

## Troubleshooting

### If loss is very high (>100):

1. Check data format matches JSONL with `{"tokens": [...], "labels": [...]}`
2. Verify tokenizer is using `is_split_into_words=True`
3. Check label vocabulary includes START_TAG, STOP_TAG, PAD

### If loss doesn't decrease:

1. Try lower learning rate (1e-5 instead of 5e-5)
2. Try smaller batch size (16 instead of 32)
3. Verify labels are correct BIO format
