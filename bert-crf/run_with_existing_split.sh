#!/bin/bash
# Script to train and evaluate with existing train/dev/test split files

# Set paths (adjust these to match your split files)
DATA_DIR="../../datasets/mave/new-labels-extra-small"
DATA_NAME="mave_positives_labels_tokens"  # Change to "mave_negatives_labels_tokens" if needed
CHECKPOINT_DIR="ckpt_mave_positives"

TRAIN_FILE="$DATA_DIR/${DATA_NAME}_train.jsonl"
DEV_FILE="$DATA_DIR/${DATA_NAME}_dev.jsonl"
TEST_FILE="$DATA_DIR/${DATA_NAME}_test.jsonl"

echo "=========================================="
echo "Training BERT-CRF with existing splits"
echo "=========================================="
echo "Train file: $TRAIN_FILE"
echo "Dev file: $DEV_FILE"
echo "Test file: $TEST_FILE"
echo ""

# Train
python3 train.py \
    --train_file "$TRAIN_FILE" \
    --dev_file "$DEV_FILE" \
    --epochs 5 \
    --batch_size 2 \
    --grad_accum_steps 16 \
    --max_length 512 \
    --save_dir "$CHECKPOINT_DIR"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Evaluation on dev set"
    echo "=========================================="
    python3 evaluate.py \
        --checkpoint "$CHECKPOINT_DIR/bert_crf.pt" \
        --data_file "$DEV_FILE" \
        --batch_size 32 \
        --max_length 512
    
    echo ""
    echo "=========================================="
    echo "Evaluation on test set"
    echo "=========================================="
    python3 evaluate.py \
        --checkpoint "$CHECKPOINT_DIR/bert_crf.pt" \
        --data_file "$TEST_FILE" \
        --batch_size 32 \
        --max_length 512
else
    echo "Training failed, skipping evaluation"
    exit 1
fi

