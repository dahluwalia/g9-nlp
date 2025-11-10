"""
Data loading module for ESCI and MAVE datasets.

This module handles:
- Loading ESCI dataset from parquet files with train/test splits
- Loading MAVE dataset from JSONL files and creating splits
- Providing unified interfaces for both datasets
"""
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split


# ESCI Dataset Schema
ESCI_EXAMPLES_COLUMNS = [
    'example_id', 'query', 'query_id', 'product_id',
    'product_locale', 'esci_label', 'small_version',
    'large_version', 'split'
]

ESCI_PRODUCTS_COLUMNS = [
    'product_id', 'product_title', 'product_description',
    'product_bullet_point', 'product_brand', 'product_color',
    'product_locale'
]

# MAVE Dataset Schema
MAVE_SCHEMA = {
    'id': str,  # Product ID
    'category': str,  # Product category
    # List of attribute dicts with 'key' and 'evidences'
    'attributes': List[Dict]
}

MAVE_ATTRIBUTE_SCHEMA = {
    'key': str,  # Attribute name
    'evidences': List[Dict]  # List of evidence dicts
}

MAVE_EVIDENCE_SCHEMA = {
    'value': str,  # Attribute value text
    'pid': int,  # Product description ID
    'begin': int,  # Start character position
    'end': int  # End character position
}


def load_esci_examples(
    examples_path: str,
    split: Optional[str] = None
) -> pd.DataFrame:
    """
    Load ESCI examples dataset.

    Args:
        examples_path: Path to shopping_queries_dataset_examples.parquet
        split: Optional filter by split ('train' or 'test').
               If None, returns all.

    Returns:
        DataFrame with ESCI examples
    """
    df = pd.read_parquet(examples_path)
    if split:
        df = df[df['split'] == split]
    return df


def load_esci_products(products_path: str) -> pd.DataFrame:
    """
    Load ESCI products dataset.

    Args:
        products_path: Path to shopping_queries_dataset_products.parquet

    Returns:
        DataFrame with ESCI products
    """
    return pd.read_parquet(products_path)


def load_esci_dataset(
    examples_path: str,
    products_path: str,
    split: Optional[str] = None,
    merge: bool = True
) -> pd.DataFrame:
    """
    Load and optionally merge ESCI examples and products.

    Args:
        examples_path: Path to shopping_queries_dataset_examples.parquet
        products_path: Path to shopping_queries_dataset_products.parquet
        split: Optional filter by split ('train' or 'test')
        merge: If True, merge examples with products on product_id

    Returns:
        Merged DataFrame if merge=True, otherwise tuple of (examples, products)
    """
    examples = load_esci_examples(examples_path, split=split)
    products = load_esci_products(products_path)

    if merge:
        # Merge on product_id and product_locale for safety
        merged = examples.merge(
            products,
            on=['product_id', 'product_locale'],
            how='left'
        )
        return merged
    else:
        return examples, products


def get_esci_splits(
    examples_path: str,
    products_path: str,
    dev_ratio: float = 0.1,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Get train/dev/test splits for ESCI dataset.

    Args:
        examples_path: Path to shopping_queries_dataset_examples.parquet
        products_path: Path to shopping_queries_dataset_products.parquet
        dev_ratio: Ratio of training data to use for dev set
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_df, dev_df, test_df) DataFrames
    """
    # Load train and test splits
    train_examples = load_esci_examples(examples_path, split='train')
    test_examples = load_esci_examples(examples_path, split='test')
    products = load_esci_products(products_path)

    # Split train into train and dev
    stratify_col = None
    if 'esci_label' in train_examples.columns:
        stratify_col = train_examples['esci_label']
    train_examples, dev_examples = train_test_split(
        train_examples,
        test_size=dev_ratio,
        random_state=random_state,
        stratify=stratify_col
    )

    # Merge with products
    train_df = train_examples.merge(
        products,
        on=['product_id', 'product_locale'],
        how='left'
    )
    dev_df = dev_examples.merge(
        products,
        on=['product_id', 'product_locale'],
        how='left'
    )
    test_df = test_examples.merge(
        products,
        on=['product_id', 'product_locale'],
        how='left'
    )

    return train_df, dev_df, test_df


def load_mave_jsonl(file_path: str) -> List[Dict]:
    """
    Load MAVE dataset from JSONL file.

    Args:
        file_path: Path to MAVE JSONL file

    Returns:
        List of dictionaries, each representing a product with attributes
    """
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def load_mave_dataset(
    positives_path: str,
    negatives_path: Optional[str] = None
) -> List[Dict]:
    """
    Load MAVE dataset from positive and optionally negative labels.

    Args:
        positives_path: Path to mave_positives_labels.jsonl
        negatives_path: Optional path to mave_negatives_labels.jsonl

    Returns:
        Combined list of all products
    """
    data = load_mave_jsonl(positives_path)
    if negatives_path:
        negatives = load_mave_jsonl(negatives_path)
        data.extend(negatives)
    return data


def get_mave_splits(
    positives_path: Optional[str] = None,
    negatives_path: Optional[str] = None,
    cleaned_path: Optional[str] = None,
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
    random_state: int = 42
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Get train/dev/test splits for MAVE dataset.

    Args:
        positives_path: Path to mave_positives_labels.jsonl (legacy format)
        negatives_path: Optional path to mave_negatives_labels.jsonl (legacy)
        cleaned_path: Path to cleaned MAVE file with paragraphs (new format)
        train_ratio: Ratio of data for training (default 0.8)
        dev_ratio: Ratio of data for dev (default 0.1, test gets remainder)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (train_data, dev_data, test_data) lists
    """
    # Prefer cleaned files if provided, otherwise use label files
    if cleaned_path:
        if isinstance(cleaned_path, dict):
            # Multiple cleaned files (positives and negatives)
            if 'positives' in cleaned_path and 'negatives' in cleaned_path:
                data = load_mave_jsonl(cleaned_path['positives'])
                if Path(cleaned_path['negatives']).exists():
                    negatives = load_mave_jsonl(cleaned_path['negatives'])
                    data.extend(negatives)
            elif 'cleaned' in cleaned_path:
                # Single cleaned file
                data = load_mave_jsonl(cleaned_path['cleaned'])
            else:
                data = load_mave_dataset(positives_path, negatives_path)
        elif Path(cleaned_path).exists():
            # Single cleaned file path (string)
            data = load_mave_jsonl(cleaned_path)
        else:
            data = load_mave_dataset(positives_path, negatives_path)
    else:
        data = load_mave_dataset(positives_path, negatives_path)

    # First split: train vs (dev + test)
    train_size = train_ratio
    temp_size = 1 - train_ratio
    train_data, temp_data = train_test_split(
        data,
        train_size=train_size,
        random_state=random_state
    )

    # Second split: dev vs test
    dev_size = dev_ratio / temp_size  # Adjust for remaining data
    dev_data, test_data = train_test_split(
        temp_data,
        train_size=dev_size,
        random_state=random_state
    )

    return train_data, dev_data, test_data


def get_dataset_paths(base_dir: str = "datasets") -> Dict[str, Dict[str, str]]:
    """
    Get standard paths for ESCI and MAVE datasets.

    Args:
        base_dir: Base directory containing esci/ and mave/ folders

    Returns:
        Dictionary with dataset paths
    """
    base = Path(base_dir)
    esci_examples = (
        base / 'esci' / 'shopping_queries_dataset_examples.parquet'
    )
    esci_products = (
        base / 'esci' / 'shopping_queries_dataset_products.parquet'
    )

    # Check for cleaned MAVE files first
    # (from clean_amazon_product_metadata_main.sh)
    # The script outputs to reproduce/ folder
    mave_reproduce_pos = base / 'mave' / 'reproduce' / 'mave_positives.jsonl'
    mave_reproduce_neg = base / 'mave' / 'reproduce' / 'mave_negatives.jsonl'
    mave_cleaned = (
        base / 'mave' / 'cleaned_amazon_product_metadata.jsonl'
    )
    mave_positives = (
        base / 'mave' / 'labels' / 'mave_positives_labels.jsonl'
    )
    mave_negatives = (
        base / 'mave' / 'labels' / 'mave_negatives_labels.jsonl'
    )

    # Use cleaned files if they exist (combine positives and negatives)
    # Otherwise fall back to label files
    if mave_reproduce_pos.exists() and mave_reproduce_neg.exists():
        # Return both paths - we'll combine them in get_mave_splits
        mave_data_paths = {
            'positives': str(mave_reproduce_pos),
            'negatives': str(mave_reproduce_neg)
        }
    elif mave_cleaned.exists():
        mave_data_paths = {'cleaned': str(mave_cleaned)}
    else:
        mave_data_paths = None

    return {
        'esci': {
            'examples': str(esci_examples),
            'products': str(esci_products)
        },
        'mave': {
            'cleaned': mave_data_paths,  # Cleaned files from metadata
            'positives': str(mave_positives),
            'negatives': str(mave_negatives)
        }
    }


# Example usage functions
def load_esci_for_ner(
    examples_path: str,
    products_path: str,
    split: str = 'train'
) -> List[Dict]:
    """
    Load ESCI data formatted for NER training.

    Args:
        examples_path: Path to examples parquet
        products_path: Path to products parquet
        split: 'train', 'test', or None for all

    Returns:
        List of dicts with 'query' and product fields for NER
    """
    df = load_esci_dataset(examples_path, products_path, split=split)
    # Convert to list of dicts
    return df.to_dict('records')


def load_mave_for_ner(
    positives_path: str,
    negatives_path: Optional[str] = None
) -> List[Dict]:
    """
    Load MAVE data formatted for NER training.

    Args:
        positives_path: Path to positives JSONL
        negatives_path: Optional path to negatives JSONL

    Returns:
        List of dicts with attributes and evidences for NER
    """
    return load_mave_dataset(positives_path, negatives_path)
