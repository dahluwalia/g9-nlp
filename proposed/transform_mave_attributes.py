#!/usr/bin/env python3
"""
Transform MAVE dataset attributes to a standardized finite set.

This script maps diverse attribute names to a canonical set of attributes
for attribute-value extraction from natural language queries.

Usage:
    python transform_mave_attributes.py input.jsonl output.jsonl --mapping mapping.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm


def load_mapping(mapping_path: str) -> Dict[str, str]:
    """
    Load attribute mapping from JSON file.

    Expected format:
    {
        "Color": ["color", "colour", "Color", "COLOR"],
        "Size": ["size", "Size", "SIZE", "dimensions"],
        ...
    }
    """
    with open(mapping_path, 'r', encoding='utf-8') as f:
        mapping_data = json.load(f)

    # Create reverse mapping: variant -> canonical
    reverse_mapping = {}
    for canonical, variants in mapping_data.items():
        for variant in variants:
            reverse_mapping[variant.lower()] = canonical
            reverse_mapping[variant] = canonical  # Also keep original case

    return reverse_mapping


def create_default_mapping() -> Dict[str, str]:
    """
    Create a default mapping based on common e-commerce attributes.

    This is a starting point - you should customize this based on
    your analysis results.
    """
    # Common e-commerce attributes
    default_mappings = {
        'Color': ['color', 'colour', 'Color', 'COLOR', 'Colour', 'COLOUR'],
        'Size': ['size', 'Size', 'SIZE', 'dimensions', 'Dimensions'],
        'Material': ['material', 'Material', 'MATERIAL', 'fabric', 'Fabric'],
        'Brand': ['brand', 'Brand', 'BRAND', 'manufacturer', 'Manufacturer'],
        'Style': ['style', 'Style', 'STYLE', 'type', 'Type'],
        'Pattern': ['pattern', 'Pattern', 'PATTERN', 'design', 'Design'],
        'Weight': ['weight', 'Weight', 'WEIGHT'],
        'Length': ['length', 'Length', 'LENGTH'],
        'Width': ['width', 'Width', 'WIDTH'],
        'Height': ['height', 'Height', 'HEIGHT'],
        'Price': ['price', 'Price', 'PRICE', 'cost', 'Cost'],
    }

    reverse_mapping = {}
    for canonical, variants in default_mappings.items():
        for variant in variants:
            reverse_mapping[variant.lower()] = canonical
            reverse_mapping[variant] = canonical

    return reverse_mapping


def normalize_attribute_name(
    attr_name: str,
    mapping: Dict[str, str],
    default_unknown: str = None
) -> str:
    """
    Normalize an attribute name using the mapping.

    Args:
        attr_name: Original attribute name
        mapping: Mapping dictionary (variant -> canonical)
        default_unknown: Default name for unmapped attributes
                         (if None, keeps original)

    Returns:
        Normalized attribute name
    """
    # Try exact match first
    if attr_name in mapping:
        return mapping[attr_name]

    # Try lowercase match
    attr_lower = attr_name.lower().strip()
    if attr_lower in mapping:
        return mapping[attr_lower]

    # Try fuzzy matching (simple substring matching)
    for variant, canonical in mapping.items():
        if variant.lower() in attr_lower or attr_lower in variant.lower():
            return canonical

    # Return default or original
    if default_unknown:
        return default_unknown
    return attr_name


def transform_record(
    record: Dict,
    mapping: Dict[str, str],
    default_unknown: str = None,
    keep_unmapped: bool = True
) -> Dict:
    """
    Transform a single MAVE record to use canonical attribute names.

    Args:
        record: Original MAVE record
        mapping: Attribute name mapping
        default_unknown: Default name for unmapped attributes
        keep_unmapped: If False, drop unmapped attributes

    Returns:
        Transformed record
    """
    transformed = record.copy()

    if 'attributes' not in transformed:
        return transformed

    new_attributes = []
    for attr in transformed['attributes']:
        if not isinstance(attr, dict):
            continue

        original_key = attr.get('key', '').strip()
        if not original_key:
            continue

        # Normalize attribute name
        normalized_key = normalize_attribute_name(
            original_key,
            mapping,
            default_unknown
        )

        # Skip if unmapped and we're not keeping unmapped
        if not keep_unmapped and normalized_key == original_key:
            if default_unknown is None:
                continue

        # Create new attribute entry
        new_attr = attr.copy()
        new_attr['key'] = normalized_key
        new_attr['original_key'] = original_key  # Keep original for reference

        new_attributes.append(new_attr)

    transformed['attributes'] = new_attributes
    return transformed


def transform_mave_file(
    input_path: str,
    output_path: str,
    mapping: Dict[str, str],
    default_unknown: str = None,
    keep_unmapped: bool = True,
    verbose: bool = True
):
    """
    Transform MAVE JSONL file to use canonical attribute names.

    Args:
        input_path: Input JSONL file path
        output_path: Output JSONL file path
        mapping: Attribute name mapping
        default_unknown: Default name for unmapped attributes
        keep_unmapped: If False, drop unmapped attributes
        verbose: Show progress if True
    """
    transformed_count = 0
    total_count = 0
    unmapped_attributes = set()

    # Count lines for progress bar
    if verbose:
        print("Counting lines...")
        with open(input_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
        print(f"Found {total_lines:,} lines. Starting transformation...\n")
    else:
        total_lines = None

    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        pbar = tqdm(
            infile,
            total=total_lines,
            desc="Transforming",
            unit="lines",
            disable=not verbose
        )

        for line in pbar:
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                total_count += 1

                # Track unmapped attributes
                if 'attributes' in record:
                    for attr in record.get('attributes', []):
                        original_key = attr.get('key', '').strip()
                        if original_key:
                            normalized = normalize_attribute_name(
                                original_key,
                                mapping,
                                default_unknown
                            )
                            if normalized == original_key and default_unknown is None:
                                unmapped_attributes.add(original_key)

                # Transform record
                transformed = transform_record(
                    record,
                    mapping,
                    default_unknown,
                    keep_unmapped
                )

                # Check if anything changed
                if record != transformed:
                    transformed_count += 1

                # Write transformed record
                outfile.write(
                    json.dumps(transformed, ensure_ascii=False) + '\n'
                )

                if verbose:
                    pbar.set_postfix({
                        'transformed': transformed_count,
                        'unmapped': len(unmapped_attributes)
                    })

            except json.JSONDecodeError as e:
                if verbose:
                    pbar.write(f"Warning: Skipping invalid JSON: {e}")
                continue
            except Exception as e:
                if verbose:
                    pbar.write(f"Warning: Error processing record: {e}")
                continue

        pbar.close()

    if verbose:
        print("\nTransformation complete!")
        print(f"Total records: {total_count:,}")
        print(f"Records with transformed attributes: {transformed_count:,}")
        print(f"Unmapped attributes found: {len(unmapped_attributes):,}")
        if unmapped_attributes:
            print("\nUnmapped attributes (consider adding to mapping):")
            for attr in sorted(unmapped_attributes)[:20]:
                print(f"  - {attr}")
            if len(unmapped_attributes) > 20:
                print(f"  ... and {len(unmapped_attributes) - 20} more")
        print(f"\nOutput written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Transform MAVE attributes to canonical set"
    )
    parser.add_argument(
        'input',
        help='Input MAVE JSONL file'
    )
    parser.add_argument(
        'output',
        help='Output JSONL file'
    )
    parser.add_argument(
        '--mapping',
        help='JSON file with attribute mapping (see script for format)'
    )
    parser.add_argument(
        '--default-unknown',
        help='Default attribute name for unmapped attributes'
    )
    parser.add_argument(
        '--drop-unmapped',
        action='store_true',
        help='Drop attributes that cannot be mapped'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress progress output'
    )

    args = parser.parse_args()

    # Load or create mapping
    if args.mapping and Path(args.mapping).exists():
        print(f"Loading mapping from: {args.mapping}")
        mapping = load_mapping(args.mapping)
    else:
        print("Using default mapping (consider creating custom mapping)")
        mapping = create_default_mapping()
        if args.mapping:
            # Save default mapping as template
            default_mapping = {
                'Color': ['color', 'colour', 'Color'],
                'Size': ['size', 'Size', 'dimensions'],
                # Add more as needed
            }
            with open(args.mapping, 'w', encoding='utf-8') as f:
                json.dump(default_mapping, f, indent=2)
            print(f"Created default mapping template: {args.mapping}")
            print("Please edit it and re-run the script")

    # Transform file
    transform_mave_file(
        args.input,
        args.output,
        mapping,
        default_unknown=args.default_unknown,
        keep_unmapped=not args.drop_unmapped,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()

