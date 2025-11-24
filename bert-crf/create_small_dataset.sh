#!/bin/bash
# Script to create a small subset of the MAVE dataset for quick testing

# Set paths
DATA_DIR="../../datasets/mave/new-labels"
DATA_NAME="mave_positives_labels_tokens"
OUTPUT_DIR="../../datasets/mave/new-labels-extra-small"
FRACTION=0.001  # 1% of the data (change to 0.05 for 5%, 0.1 for 10%, etc.)

echo "=========================================="
echo "Creating small dataset subset"
echo "=========================================="
echo "Source: $DATA_DIR"
echo "Output: $OUTPUT_DIR"
echo "Fraction: ${FRACTION} (${FRACTION}%)"
echo ""

python3 create_small_dataset.py \
    --data_dir "$DATA_DIR" \
    --data_name "$DATA_NAME" \
    --output_dir "$OUTPUT_DIR" \
    --fraction "$FRACTION"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "Small dataset created successfully!"
    echo "=========================================="
    echo ""
    echo "To use it, update run_with_existing_split.sh:"
    echo "  DATA_DIR=\"../../datasets/mave/new-labels-extra-small\""
else
    echo "Failed to create small dataset"
    exit 1
fi

