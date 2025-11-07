"""
Merge MAVE labels with product metadata.

This script handles large compressed product metadata files by:
1. Reading MAVE labels to get required product IDs
2. Streaming through compressed metadata (no full decompression)
3. Extracting only matching products
4. Optionally creating a sample subset
"""
import argparse
import gzip
import json
import os
from typing import Set, Optional


def load_mave_product_ids(
    positives_path: str,
    negatives_path: Optional[str] = None
) -> Set[str]:
    """
    Load all product IDs from MAVE labels.

    Args:
        positives_path: Path to mave_positives_labels.jsonl
        negatives_path: Optional path to mave_negatives_labels.jsonl

    Returns:
        Set of product IDs that need metadata
    """
    product_ids = set()

    # Load positive labels
    print(f"Loading product IDs from {positives_path}...")
    with open(positives_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():
                try:
                    record = json.loads(line)
                    if 'id' in record:
                        product_ids.add(record['id'])
                except json.JSONDecodeError as e:
                    print(
                        f"Warning: Skipping invalid JSON at "
                        f"line {line_num}: {e}"
                    )
                    continue

    # Load negative labels if provided
    if negatives_path and os.path.exists(negatives_path):
        print(f"Loading product IDs from {negatives_path}...")
        with open(negatives_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                if line.strip():
                    try:
                        record = json.loads(line)
                        if 'id' in record:
                            product_ids.add(record['id'])
                    except json.JSONDecodeError as e:
                        print(
                            f"Warning: Skipping invalid JSON at "
                            f"line {line_num}: {e}"
                        )
                        continue

    print(f"Found {len(product_ids)} unique product IDs")
    return product_ids


def stream_product_metadata(
    metadata_path: str,
    required_ids: Set[str],
    output_path: str,
    id_field: str = 'id',
    sample_size: Optional[int] = None,
    max_products: Optional[int] = None
):
    """
    Stream through compressed product metadata and extract matching products.

    Args:
        metadata_path: Path to compressed product metadata file
        required_ids: Set of product IDs to extract
        output_path: Path to save merged output
        id_field: Field name for product ID (default: 'id')
        sample_size: If provided, only extract this many products
                     (random sample)
        max_products: Maximum number of products to process (for testing)
    """
    # Determine if file is compressed
    is_gzipped = (
        metadata_path.endswith('.gz') or metadata_path.endswith('.gzip')
    )

    # Sample IDs if requested
    if sample_size and sample_size < len(required_ids):
        import random
        required_ids = set(random.sample(list(required_ids), sample_size))
        print(
            f"Sampling {sample_size} products from "
            f"{len(required_ids)} required IDs"
        )

    found_products = {}
    processed = 0
    found_count = 0

    print(f"\nStreaming through metadata file: {metadata_path}")
    print(f"Looking for {len(required_ids)} products...")

    try:
        # Open file (compressed or uncompressed)
        if is_gzipped:
            file_handle = gzip.open(metadata_path, 'rt', encoding='utf-8')
        else:
            file_handle = open(metadata_path, 'r', encoding='utf-8')

        with file_handle as f:
            for line_num, line in enumerate(f, 1):
                if max_products and processed >= max_products:
                    print(f"\nReached max_products limit ({max_products})")
                    break

                if line_num % 100000 == 0:
                    print(
                        f"Processed {line_num:,} lines, "
                        f"found {found_count} products, "
                        f"remaining: {len(required_ids)}"
                    )

                if not line.strip():
                    continue

                try:
                    product = json.loads(line)
                    # Try multiple common ID field names
                    # Note: 'asin' is common in Amazon data
                    product_id = (
                        product.get(id_field) or
                        product.get('asin') or
                        product.get('product_id') or
                        product.get('id')
                    )

                    # Warn if this looks like review data, not metadata
                    if 'reviewText' in product and 'asin' in product:
                        if processed == 1:  # Only warn once
                            warning_msg = (
                                "\n" + "!" * 60 + "\n"
                                "WARNING: File appears to contain REVIEW "
                                "DATA, not product metadata!\n"
                                "MAVE labels reference product descriptions "
                                "(title, description, bullet points) via "
                                "'pid' and character positions.\n"
                                "You may need 'All_Amazon_Meta.json' instead "
                                "of 'All_Amazon_Review.json.gz'.\n"
                                "Continuing anyway to extract matching "
                                "products...\n" + "!" * 60 + "\n"
                            )
                            print(warning_msg)

                    if product_id and product_id in required_ids:
                        found_products[product_id] = product
                        found_count += 1
                        required_ids.discard(product_id)

                        # Stop early if we found all required products
                        if not required_ids:
                            print("\nFound all required products!")
                            break

                except json.JSONDecodeError:
                    # Skip invalid JSON lines
                    continue
                except Exception as e:
                    print(f"Warning: Error processing line {line_num}: {e}")
                    continue

                processed += 1

    except FileNotFoundError:
        print(f"Error: File not found: {metadata_path}")
        return
    except Exception as e:
        print(f"Error reading metadata file: {e}")
        return

    print("\nProcessing complete:")
    print(f"  - Processed {processed:,} lines")
    print(f"  - Found {found_count} matching products")
    print(f"  - Missing {len(required_ids)} products")

    # Save found products
    print(f"\nSaving merged data to {output_path}...")
    output_dir = (
        os.path.dirname(output_path) if os.path.dirname(output_path) else '.'
    )
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for product_id, product in found_products.items():
            f.write(json.dumps(product) + '\n')

    print(f"Saved {len(found_products)} products to {output_path}")

    # Save missing IDs for reference
    if required_ids:
        missing_path = output_path.replace('.jsonl', '_missing_ids.txt')
        with open(missing_path, 'w', encoding='utf-8') as f:
            for product_id in sorted(required_ids):
                f.write(f"{product_id}\n")
        print(
            f"Saved {len(required_ids)} missing product IDs "
            f"to {missing_path}"
        )


def merge_mave_with_metadata(
    mave_positives_path: str,
    mave_negatives_path: Optional[str],
    metadata_path: str,
    output_path: str,
    id_field: str = 'id',
    sample_size: Optional[int] = None,
    max_products: Optional[int] = None
):
    """
    Main function to merge MAVE labels with product metadata.

    Args:
        mave_positives_path: Path to mave_positives_labels.jsonl
        mave_negatives_path: Optional path to mave_negatives_labels.jsonl
        metadata_path: Path to compressed product metadata file
        output_path: Path to save merged output
        id_field: Field name for product ID in metadata (default: 'id')
        sample_size: Optional sample size (extract only N products)
        max_products: Optional max products to process (for testing)
    """
    # Step 1: Load product IDs from MAVE labels
    product_ids = load_mave_product_ids(
        mave_positives_path,
        mave_negatives_path
    )

    if not product_ids:
        print("Error: No product IDs found in MAVE labels")
        return

    # Step 2: Stream through metadata and extract matching products
    stream_product_metadata(
        metadata_path,
        product_ids,
        output_path,
        id_field=id_field,
        sample_size=sample_size,
        max_products=max_products
    )


def main():
    parser = argparse.ArgumentParser(
        description="Merge MAVE labels with product metadata"
    )
    parser.add_argument(
        "--mave_positives",
        default="../datasets/mave/mave_positives_labels.jsonl",
        help="Path to MAVE positive labels"
    )
    parser.add_argument(
        "--mave_negatives",
        default="../datasets/mave/mave_negatives_labels.jsonl",
        help="Path to MAVE negative labels (optional)"
    )
    parser.add_argument(
        "--metadata",
        required=True,
        help="Path to compressed product metadata file (.json.gz or .json). "
             "Note: MAVE requires product metadata (All_Amazon_Meta.json), "
             "not review data (All_Amazon_Review.json.gz)"
    )
    parser.add_argument(
        "--output",
        default="../datasets/mave/merged_metadata.jsonl",
        help="Output path for merged data"
    )
    parser.add_argument(
        "--id_field",
        default="id",
        help="Field name for product ID in metadata (default: 'id')"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Optional: Only extract this many products (random sample)"
    )
    parser.add_argument(
        "--max_products",
        type=int,
        default=None,
        help="Optional: Maximum products to process (for testing)"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("MAVE Metadata Merger")
    print("=" * 60)
    print(f"MAVE Positives: {args.mave_positives}")
    if args.mave_negatives:
        print(f"MAVE Negatives: {args.mave_negatives}")
    print(f"Product Metadata: {args.metadata}")
    print(f"Output: {args.output}")
    print(f"ID Field: {args.id_field}")
    if args.sample_size:
        print(f"Sample Size: {args.sample_size}")
    if args.max_products:
        print(f"Max Products: {args.max_products}")
    print("=" * 60)

    merge_mave_with_metadata(
        args.mave_positives,
        args.mave_negatives if os.path.exists(args.mave_negatives) else None,
        args.metadata,
        args.output,
        id_field=args.id_field,
        sample_size=args.sample_size,
        max_products=args.max_products
    )


if __name__ == "__main__":
    main()
