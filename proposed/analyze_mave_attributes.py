#!/usr/bin/env python3
"""
Analyze MAVE dataset attributes to understand the attribute space.

This script helps identify:
- All unique attribute names (keys)
- Frequency of each attribute
- Common attribute patterns
- Suggestions for attribute normalization/mapping

Usage:
    python analyze_mave_attributes.py [input_file.jsonl]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from tqdm import tqdm


def load_mave_jsonl(file_path: str) -> List[Dict]:
    """Load MAVE dataset from JSONL file."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def analyze_attributes(data: List[Dict]) -> Dict:
    """
    Analyze attributes in MAVE dataset.

    Returns:
        Dictionary with analysis results
    """
    attribute_counter = Counter()
    attribute_value_counts = defaultdict(Counter)
    products_with_attributes = 0
    total_attributes = 0
    attribute_lengths = defaultdict(list)

    print("Analyzing attributes...")
    for record in tqdm(data, desc="Processing records"):
        if 'attributes' not in record:
            continue

        products_with_attributes += 1
        attributes = record.get('attributes', [])

        for attr in attributes:
            if not isinstance(attr, dict):
                continue

            attr_key = attr.get('key', '').strip()
            if not attr_key:
                continue

            total_attributes += 1
            attribute_counter[attr_key] += 1

            # Count values per attribute
            evidences = attr.get('evidences', [])
            value_count = len(evidences)
            attribute_value_counts[attr_key][value_count] += 1

            # Track attribute name length
            attribute_lengths[attr_key].append(len(attr_key))

    # Calculate statistics
    unique_attributes = len(attribute_counter)
    most_common = attribute_counter.most_common(50)

    # Find similar attribute names (for normalization suggestions)
    attribute_lower = {}
    for attr in attribute_counter.keys():
        attr_lower = attr.lower().strip()
        if attr_lower not in attribute_lower:
            attribute_lower[attr_lower] = []
        attribute_lower[attr_lower].append(attr)

    # Find case variations and similar names
    similar_attributes = defaultdict(list)
    for attr_lower, attrs in attribute_lower.items():
        if len(attrs) > 1:
            similar_attributes[attr_lower] = attrs

    return {
        'total_products': len(data),
        'products_with_attributes': products_with_attributes,
        'total_attributes': total_attributes,
        'unique_attributes': unique_attributes,
        'attribute_counter': attribute_counter,
        'attribute_value_counts': dict(attribute_value_counts),
        'most_common': most_common,
        'similar_attributes': dict(similar_attributes),
        'attribute_lengths': {
            k: {
                'min': min(v),
                'max': max(v),
                'avg': sum(v) / len(v)
            }
            for k, v in attribute_lengths.items()
        }
    }


def print_analysis(results: Dict):
    """Print analysis results in a readable format."""
    print("\n" + "=" * 80)
    print("MAVE ATTRIBUTE ANALYSIS")
    print("=" * 80)

    print(f"\nDataset Statistics:")
    print(f"  Total products: {results['total_products']:,}")
    print(f"  Products with attributes: {results['products_with_attributes']:,}")
    print(f"  Total attribute instances: {results['total_attributes']:,}")
    print(f"  Unique attribute names: {results['unique_attributes']:,}")

    print(f"\n{'=' * 80}")
    print("TOP 50 MOST COMMON ATTRIBUTES")
    print("=" * 80)
    print(f"{'Rank':<6} {'Attribute Name':<40} {'Count':<10} {'% of Total':<10}")
    print("-" * 80)

    total = results['total_attributes']
    for rank, (attr, count) in enumerate(results['most_common'], 1):
        pct = (count / total) * 100
        # Truncate long attribute names
        attr_display = attr[:38] + ".." if len(attr) > 40 else attr
        print(f"{rank:<6} {attr_display:<40} {count:<10} {pct:>6.2f}%")

    # Show similar attributes (case variations, etc.)
    similar = results['similar_attributes']
    if similar:
        print(f"\n{'=' * 80}")
        print("SIMILAR ATTRIBUTE NAMES (Potential Normalization Candidates)")
        print("=" * 80)
        print("These attributes have the same lowercase form but different cases:")
        print()

        for attr_lower, attrs in sorted(similar.items()):
            if len(attrs) > 1:
                counts = [
                    (attr, results['attribute_counter'][attr])
                    for attr in attrs
                ]
                counts.sort(key=lambda x: x[1], reverse=True)
                print(f"  '{attr_lower}':")
                for attr, count in counts:
                    print(f"    - '{attr}' ({count:,} occurrences)")

    # Show attribute value distribution
    print(f"\n{'=' * 80}")
    print("ATTRIBUTE VALUE DISTRIBUTION (Top 20)")
    print("=" * 80)
    print("Number of values per attribute instance:")
    print()

    value_dist = defaultdict(int)
    for attr_key, value_counts in list(
        results['attribute_value_counts'].items()
    )[:20]:
        for value_count, freq in value_counts.items():
            value_dist[value_count] += freq

    for value_count in sorted(value_dist.keys()):
        freq = value_dist[value_count]
        pct = (freq / total) * 100
        print(f"  {value_count} value(s): {freq:,} instances ({pct:.2f}%)")

    # Show all unique attributes (for reference)
    print(f"\n{'=' * 80}")
    print("ALL UNIQUE ATTRIBUTE NAMES")
    print("=" * 80)
    print("(Sorted alphabetically)")
    print()

    all_attrs = sorted(results['attribute_counter'].keys())
    for i, attr in enumerate(all_attrs, 1):
        count = results['attribute_counter'][attr]
        print(f"  {i:4d}. {attr:<50} ({count:,} occurrences)")

    print(f"\n{'=' * 80}")
    print("ANALYSIS COMPLETE")
    print("=" * 80)


def save_analysis_json(results: Dict, output_path: str):
    """Save analysis results to JSON file."""
    # Convert Counter objects to dicts for JSON serialization
    json_results = {
        'total_products': results['total_products'],
        'products_with_attributes': results['products_with_attributes'],
        'total_attributes': results['total_attributes'],
        'unique_attributes': results['unique_attributes'],
        'attribute_counter': dict(results['attribute_counter']),
        'attribute_value_counts': results['attribute_value_counts'],
        'most_common': results['most_common'],
        'similar_attributes': results['similar_attributes'],
        'attribute_lengths': results['attribute_lengths']
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False)

    print(f"\nAnalysis saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze MAVE dataset attributes"
    )
    parser.add_argument(
        'input',
        nargs='?',
        default='../datasets/mave/reproduce/mave_positives.jsonl',
        help='Input MAVE JSONL file (default: datasets/mave/reproduce/mave_positives.jsonl)'
    )
    parser.add_argument(
        '--output',
        help='Save analysis to JSON file'
    )
    parser.add_argument(
        '--negatives',
        help='Also analyze negatives file'
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading data from: {args.input}")
    data = load_mave_jsonl(args.input)

    if args.negatives:
        print(f"Loading negatives from: {args.negatives}")
        negatives = load_mave_jsonl(args.negatives)
        data.extend(negatives)

    if not data:
        print("Error: No data loaded!")
        sys.exit(1)

    # Analyze
    results = analyze_attributes(data)

    # Print results
    print_analysis(results)

    # Save if requested
    if args.output:
        save_analysis_json(results, args.output)


if __name__ == '__main__':
    main()

