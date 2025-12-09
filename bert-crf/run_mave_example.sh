#!/bin/bash
# Example script to train and evaluate BERT-CRF on MAVE data

# Set the data file (change this to positives or negatives)
DATA_FILE="../../datasets/mave/new-labels-small/mave_positives_labels_tokens.jsonl"
CHECKPOINT_DIR="ckpt_mave_positives"

echo "=========================================="
echo "Training BERT-CRF on MAVE data"
echo "Using 70/15/15 train/dev/test split"
echo "=========================================="
python3 train_mave.py \
    --data_file "$DATA_FILE" \
    --train_ratio 0.7 \
    --dev_ratio 0.15 \
    --test_ratio 0.15 \
    --epochs 5 \
    --batch_size 32 \
    --max_length 512 \
    --save_dir "$CHECKPOINT_DIR"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Evaluation on dev split"
    echo "=========================================="
    # The dev file is created during training
    DEV_FILE="${DATA_FILE%.jsonl}_dev.jsonl"
    if [ -f "$DEV_FILE" ]; then
        python3 evaluate.py \
            --checkpoint "$CHECKPOINT_DIR/bert_crf.pt" \
            --data_file "$DEV_FILE" \
            --batch_size 32 \
            --max_length 512
    else
        echo "Dev file not found: $DEV_FILE"
    fi
    
    echo ""
    echo "=========================================="
    echo "Evaluation on test split"
    echo "=========================================="
    # The test file is created during training
    TEST_FILE="${DATA_FILE%.jsonl}_test.jsonl"
    if [ -f "$TEST_FILE" ]; then
        python3 evaluate.py \
            --checkpoint "$CHECKPOINT_DIR/bert_crf.pt" \
            --data_file "$TEST_FILE" \
            --batch_size 32 \
            --max_length 512
    else
        echo "Test file not found: $TEST_FILE"
    fi
else
    echo "Training failed, skipping evaluation"
    exit 1
fi

