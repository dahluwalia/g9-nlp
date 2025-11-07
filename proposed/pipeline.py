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
            metadata.packages_distributions = importlib_metadata.packages_distributions
        except ImportError:
            pass  # importlib_metadata not available, will use fallback
except ImportError:
    pass

import argparse
import json
import os
import sys
import tempfile
from typing import Dict, List

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import classification_report
from tqdm import tqdm

# Add the script's directory to Python path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Local imports (after sys.path modification)
from data import TagSchema, NERDataset  # noqa: E402
from models import BertCRF  # noqa: E402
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
    """Train NER model."""
    # Create temporary CoNLL files
    with tempfile.TemporaryDirectory() as tmpdir:
        train_path = os.path.join(tmpdir, 'train.txt')
        dev_path = os.path.join(tmpdir, 'dev.txt')

        write_ner_to_conll(train_data, train_path)
        write_ner_to_conll(dev_data, dev_path)

        # Load schema
        with open(schema_path, 'r', encoding='utf-8') as f:
            sc = json.load(f)
        attributes = sc["attributes"]
        scheme = sc.get("tagging", "BIO")
        schema = TagSchema(attributes, scheme)

        # Tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

        # Datasets
        train_ds = NERDataset(train_path, tokenizer, schema, max_len=max_len)
        dev_ds = NERDataset(dev_path, tokenizer, schema, max_len=max_len)

        # Model
        model = BertCRF(
            model_name=model_name,
            num_tags=len(schema.tags),
            illegal_transitions=schema.illegal_transitions()
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Dataloaders
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate
        )
        dev_loader = DataLoader(
            dev_ds, batch_size=batch_size, shuffle=False, collate_fn=collate
        )

        # Optimizer & scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        total_steps = max(1, epochs * len(train_loader))
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=max(1, int(0.1 * total_steps)),
            num_training_steps=total_steps,
        )

        os.makedirs(save_dir, exist_ok=True)
        best_dev = float("inf")

        for ep in range(1, epochs + 1):
            # Train
            model.train()
            tr_loss = 0.0
            for batch in tqdm(train_loader, desc=f"Epoch {ep} train"):
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = out["loss"]

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                tr_loss += loss.item()

            tr_loss /= max(1, len(train_loader))

            # Dev
            model.eval()
            dv_loss = 0.0
            with torch.no_grad():
                for batch in tqdm(dev_loader, desc=f"Epoch {ep} dev"):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    out = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    dv_loss += out["loss"].item()

            dv_loss /= max(1, len(dev_loader))
            print(
                f"Epoch {ep}: train_loss={tr_loss:.4f}  "
                f"dev_loss={dv_loss:.4f}"
            )

            # Save best
            if dv_loss < best_dev:
                best_dev = dv_loss
                ckpt_path = os.path.join(save_dir, "bert_crf.pt")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "tags": schema.tags,
                        "model_name": model_name,
                    },
                    ckpt_path,
                )
                print(f"Saved {ckpt_path}")


def evaluate_ner(
    test_data: List[Dict[str, List[str]]],
    ckpt_path: str,
    schema_path: str,
    batch_size: int,
    max_len: int
):
    """Evaluate NER model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    tags = ckpt["tags"]
    model_name = ckpt.get("model_name", "distilbert-base-uncased")

    print(f"Loaded checkpoint from {ckpt_path}")
    print(f"Model: {model_name}")
    print(f"Tags: {tags}")

    # Load schema
    with open(schema_path, "r", encoding="utf-8") as f:
        sc = json.load(f)
    attributes = sc["attributes"]
    scheme = sc.get("tagging", "BIO")
    schema = TagSchema(attributes, scheme)

    # Tokenizer & model
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = BertCRF(
        model_name=model_name,
        num_tags=len(tags),
        illegal_transitions=schema.illegal_transitions()
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    # Create temporary test file
    with tempfile.TemporaryDirectory() as tmpdir:
        test_path = os.path.join(tmpdir, 'test.txt')
        write_ner_to_conll(test_data, test_path)

        # Test dataset
        test_ds = NERDataset(test_path, tokenizer, schema, max_len=max_len)
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate
        )

        print(f"Evaluating on {len(test_ds)} sentences...")

        all_preds, all_trues = [], []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                batch = {k: v.to(device) for k, v in batch.items()}

                # Get emissions
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                )
                emissions = out["emissions"]

                # Build decode mask
                decode_mask = (batch["labels"] != -100)

                # Decode
                paths = model.decode(emissions, mask=decode_mask)

                # Extract predictions and true labels
                labels = batch["labels"].cpu()
                for path, label_seq in zip(paths, labels):
                    valid_mask = (label_seq != -100)
                    valid_positions = valid_mask.nonzero(as_tuple=True)[0]

                    true_labels = label_seq[valid_positions].tolist()

                    if len(path) > 0:
                        pred_labels = path[:len(true_labels)]
                    else:
                        pred_labels = []

                    min_len = min(len(true_labels), len(pred_labels))
                    if min_len > 0:
                        true_labels = true_labels[:min_len]
                        pred_labels = pred_labels[:min_len]

                        all_trues.extend(true_labels)
                        all_preds.extend(pred_labels)

        # Print classification report
        print("\n" + "="*60)
        print("Classification Report:")
        print("="*60)
        print(
            classification_report(
                all_trues, all_preds, target_names=tags, zero_division=0
            )
        )
        print("="*60)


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
        "--data_dir", default="datasets",
        help="Base directory containing dataset folders"
    )
    parser.add_argument(
        "--schema", default="schema.json",
        help="Path to schema.json file"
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

    # Load schema to get attributes
    with open(args.schema, 'r', encoding='utf-8') as f:
        schema = json.load(f)
    attributes = schema.get('attributes', [])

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
        # Load MAVE data
        train_data, dev_data, test_data = get_mave_splits(
            paths['mave']['positives'],
            paths['mave']['negatives']
        )

        # Clean if requested
        if args.clean:
            print("Cleaning MAVE data...")
            train_data = clean_mave(train_data)
            dev_data = clean_mave(dev_data)
            test_data = clean_mave(test_data)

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
