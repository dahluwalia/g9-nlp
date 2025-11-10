"""
This file is the pipeline for our NLP project.

It will do the following:
1. Load in the data from the datasets folder
2. Preprocess the data by cleaning
    - Trim Whitespace
    - Unit Normalization
    - Remove filler words (stopwords)
    - Remove unnecessary punctuation
    - Typo resolution based on context
    - Stemming and Lemmatization
3. Attribute-Value Extraction
    - Finetune a BERT-based NER model
4. Context-Aware Ambiguity Resolution
    - Use a generative model to generate the most likely
      context-aware resolution
5. Allow user interaction
"""
# Fix for Python 3.8.0: importlib.metadata doesn't have packages_distributions
# Patch it with importlib_metadata backport before any other imports
try:
    from importlib import metadata
    if not hasattr(metadata, 'packages_distributions'):
        try:
            import importlib_metadata
            # Monkey-patch packages_distributions if missing
            metadata.packages_distributions = (
                importlib_metadata.packages_distributions
            )
        except ImportError:
            pass  # importlib_metadata not available, will use fallback
except ImportError:
    pass

import argparse
import json
import os
import sys
from typing import Dict, List

# Add the script's directory to Python path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Local imports (after sys.path modification)

from load_data import (  # noqa: E402
    get_esci_splits, get_mave_splits, get_dataset_paths
)
from cleaning import clean_esci, clean_mave  # noqa: E402


def convert_esci_to_ner_format(
    esci_data: List[Dict],
    attributes: List[str]
) -> List[Dict[str, List[str]]]:
    """
    Convert ESCI data to NER format (tokens, labels).

    Args:
        esci_data: List of ESCI records (from load_esci_dataset)
        attributes: List of attribute names to extract

    Returns:
        List of dicts with 'tokens' and 'labels' keys
    """
    ner_data = []
    for record in esci_data:
        # Use query as the main text
        query = str(record.get('query', ''))
        if not query:
            continue

        # Tokenize query
        tokens = query.split()
        labels = ['O'] * len(tokens)

        # Extract attributes from product fields
        # Map product fields to attributes
        field_mapping = {
            'product_brand': 'Brand',
            'product_color': 'Color',
            'product_title': 'ProductType',
        }

        # Simple extraction: look for attribute values in query
        for field, attr_name in field_mapping.items():
            if attr_name in attributes and field in record:
                value = str(record[field]).lower()
                if value and value != 'nan':
                    # Find value in query (simple substring matching)
                    query_lower = query.lower()
                    if value in query_lower:
                        # Mark tokens that match
                        value_tokens = value.split()
                        max_i = len(tokens) - len(value_tokens) + 1
                        for i in range(max_i):
                            token_seq = ' '.join(
                                tokens[i:i+len(value_tokens)]
                            ).lower()
                            if token_seq == value:
                                labels[i] = f'B-{attr_name}'
                                for j in range(1, len(value_tokens)):
                                    labels[i+j] = f'I-{attr_name}'
                                break

        ner_data.append({'tokens': tokens, 'labels': labels})

    return ner_data


def convert_mave_to_ner_format(
    mave_data: List[Dict],
    attributes: List[str]
) -> List[Dict[str, List[str]]]:
    """
    Convert MAVE data to NER format (tokens, labels).

    Args:
        mave_data: List of MAVE records
        attributes: List of attribute names to extract

    Returns:
        List of dicts with 'tokens' and 'labels' keys
    """
    ner_data = []
    for record in mave_data:
        # For MAVE, we need product description text
        # Since we don't have the full product text, we'll use
        # the attribute values and category
        text_parts = []
        if 'category' in record:
            text_parts.append(record['category'])

        # Collect all attribute values
        if 'attributes' in record:
            for attr in record['attributes']:
                attr_key = attr.get('key', '')
                if attr_key in attributes:
                    for evidence in attr.get('evidences', []):
                        value = evidence.get('value', '')
                        if value:
                            text_parts.append(value)

        if not text_parts:
            continue

        # Combine text parts
        text = ' '.join(text_parts)
        tokens = text.split()
        labels = ['O'] * len(tokens)

        # Mark attribute values
        if 'attributes' in record:
            for attr in record['attributes']:
                attr_key = attr.get('key', '')
                if attr_key in attributes:
                    for evidence in attr.get('evidences', []):
                        value = evidence.get('value', '')
                        if value:
                            value_tokens = value.split()
                            # Find and mark in text
                            max_i = len(tokens) - len(value_tokens) + 1
                            for i in range(max_i):
                                token_slice = tokens[i:i+len(value_tokens)]
                                if token_slice == value_tokens:
                                    labels[i] = f'B-{attr_key}'
                                    for j in range(1, len(value_tokens)):
                                        labels[i+j] = f'I-{attr_key}'
                                    break

        ner_data.append({'tokens': tokens, 'labels': labels})

    return ner_data


def write_ner_to_conll(
    ner_data: List[Dict[str, List[str]]],
    output_path: str
):
    """Write NER data to CoNLL format file."""
    with open(output_path, 'w', encoding='utf-8') as f:
        for record in ner_data:
            tokens = record['tokens']
            labels = record['labels']
            for token, label in zip(tokens, labels):
                f.write(f"{token} {label}\n")
            f.write("\n")


def collate(batch):
    """Collate function for DataLoader."""
    keys = batch[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.stack([b[k] for b in batch])
    return out


def train_ner(
    train_data: List[Dict[str, List[str]]],
    dev_data: List[Dict[str, List[str]]],
    schema_path: str,
    model_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_len: int,
    save_dir: str
):
    pass


def evaluate_ner(
    test_data: List[Dict[str, List[str]]],
    ckpt_path: str,
    schema_path: str,
    batch_size: int,
    max_len: int
):
    pass


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline for ESCI/MAVE NER training/evaluation"
    )
    parser.add_argument(
        "--dataset", choices=['esci', 'mave'], required=True,
        help="Dataset to use: 'esci' or 'mave'"
    )
    parser.add_argument(
        "--mode", choices=['train', 'eval'], required=True,
        help="Mode: 'train' or 'eval'"
    )
    parser.add_argument(
        "--data_dir", default="../datasets",
        help="Base directory containing dataset folders"
    )
    parser.add_argument(
        "--schema",
        default=None,
        help=(
            "Optional path to schema.json file to filter/override attributes. "
            "If not provided, attributes are extracted dynamically from data."
        )
    )
    parser.add_argument(
        "--model_name", default="distilbert-base-uncased",
        help="BERT model name"
    )
    parser.add_argument(
        "--ckpt", default="ckpt/bert_crf.pt",
        help="Checkpoint path (for eval mode)"
    )
    parser.add_argument(
        "--epochs", type=int, default=5,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--lr", type=float, default=1e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--max_len", type=int, default=128,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--save_dir", default="ckpt",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Apply cleaning pipeline to data"
    )
    parser.add_argument(
        "--dev_ratio", type=float, default=0.1,
        help="Ratio for dev split (for ESCI)"
    )

    args = parser.parse_args()

    # Get dataset paths
    paths = get_dataset_paths(args.data_dir)

    print(f"Loading {args.dataset.upper()} dataset...")

    if args.dataset == 'esci':
        # Load ESCI data
        train_df, dev_df, test_df = get_esci_splits(
            paths['esci']['examples'],
            paths['esci']['products'],
            dev_ratio=args.dev_ratio
        )

        # Convert to list of dicts
        train_data = train_df.to_dict('records')
        dev_data = dev_df.to_dict('records')
        test_data = test_df.to_dict('records')

        # Clean if requested
        if args.clean:
            print("Cleaning ESCI data...")
            train_data = clean_esci(train_data)
            dev_data = clean_esci(dev_data)
            test_data = clean_esci(test_data)

        # Convert to NER format
        print("Converting to NER format...")
        train_ner_data = convert_esci_to_ner_format(train_data, attributes)
        dev_ner_data = convert_esci_to_ner_format(dev_data, attributes)
        test_ner_data = convert_esci_to_ner_format(test_data, attributes)

    elif args.dataset == 'mave':
        # Load MAVE data (prefer cleaned file if available)
        train_data, dev_data, test_data = get_mave_splits(
            positives_path=paths['mave']['positives'],
            negatives_path=paths['mave']['negatives'],
            cleaned_path=paths['mave'].get('cleaned')
        )

        # Clean if requested
        if args.clean:
            print("Cleaning MAVE data...")
            train_data = clean_mave(train_data)
            dev_data = clean_mave(dev_data)
            test_data = clean_mave(test_data)

        # Extract all unique attributes from the dataset
        all_attributes = set()
        for record in train_data + dev_data + test_data:
            if 'attributes' in record:
                for attr in record['attributes']:
                    attr_key = attr.get('key', '')
                    if attr_key:
                        all_attributes.add(attr_key)
        attributes = sorted(list(all_attributes))
        print(
            f"Found {len(attributes)} unique attributes in MAVE dataset: "
            f"{attributes}"
        )

        # Convert to NER format
        print("Converting to NER format...")
        train_ner_data = convert_mave_to_ner_format(train_data, attributes)
        dev_ner_data = convert_mave_to_ner_format(dev_data, attributes)
        test_ner_data = convert_mave_to_ner_format(test_data, attributes)

    print(f"Train: {len(train_ner_data)} examples")
    print(f"Dev: {len(dev_ner_data)} examples")
    print(f"Test: {len(test_ner_data)} examples")

    if args.mode == 'train':
        print("\nStarting training...")
        train_ner(
            train_ner_data, dev_ner_data,
            args.schema, args.model_name,
            args.epochs, args.batch_size, args.lr,
            args.max_len, args.save_dir
        )
    elif args.mode == 'eval':
        print("\nStarting evaluation...")
        evaluate_ner(
            test_ner_data, args.ckpt, args.schema,
            args.batch_size, args.max_len
        )


if __name__ == "__main__":
    main()
