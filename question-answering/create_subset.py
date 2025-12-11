import argparse
import json
import random
from pathlib import Path


def passes_filters(example, categories=None, attributes=None):
    """Check if example passes category and attribute filters.

    Args:
        example: Parsed JSON example
        categories: List of categories to filter by (None = all categories)
        attributes: List of attributes to filter by (None = all attributes)

    Returns:
        True if example passes all filters
    """
    # Check category filter
    if categories is not None:
        if example['category'] not in categories:
            return False

    # Check attribute filter
    if attributes is not None:
        attribute_key = example['attributes'][0]['key']
        if attribute_key not in attributes:
            return False

    return True


def has_evidence(line, categories=None, attributes=None):
    """Check if a JSONL line contains evidence (positive example) and passes filters.

    Args:
        line: JSONL line string
        categories: List of categories to filter by (None = all categories)
        attributes: List of attributes to filter by (None = all attributes)

    Returns:
        (is_positive, passes_filter) tuple
    """
    example = json.loads(line)

    # Check filters first
    if not passes_filters(example, categories, attributes):
        return None, False

    # Check if positive
    evidences = example['attributes'][0].get('evidences', [])
    is_positive = len(evidences) > 0

    return is_positive, True


def count_positives_negatives(input_file, categories=None, attributes=None):
    """FCount total positives and negatives.

    Args:
        input_file: Path to input JSONL file
        categories: List of categories to filter by (None = all categories)
        attributes: List of attributes to filter by (None = all attributes)

    Returns:
        (num_positives, num_negatives)
    """
    num_positives = 0
    num_negatives = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            is_positive, passes = has_evidence(line, categories, attributes)
            if not passes:
                continue

            if is_positive:
                num_positives += 1
            else:
                num_negatives += 1

    return num_positives, num_negatives


def create_balanced_subset(input_file, output_file, num_positives, num_negatives,
                          categories=None, attributes=None, seed=42):
    """Create balanced subset.
    Args:
        input_file: Input JSONL file path
        output_file: Output JSONL file path
        num_positives: Target number of positive examples
        num_negatives: Target number of negative examples
        categories: List of categories to filter by (None = all categories)
        attributes: List of attributes to filter by (None = all attributes)
        seed: Random seed for reproducibility
    """
    random.seed(seed)
    total_positives, total_negatives = count_positives_negatives(input_file, categories, attributes)

    print(f"  Total positives: {total_positives}")
    print(f"  Total negatives: {total_negatives}")

    # Calculate sampling probabilities
    if num_positives > total_positives:
        print(f"Warning: Requested {num_positives} positives but only {total_positives} available")
        num_positives = total_positives

    if num_negatives > total_negatives:
        print(f"Warning: Requested {num_negatives} negatives but only {total_negatives} available")
        num_negatives = total_negatives

    prob_positive = num_positives / total_positives
    prob_negative = num_negatives / total_negatives

    print(f"\nSampling probabilities:")
    print(f"  Positive: {prob_positive:.4f} ({num_positives}/{total_positives})")
    print(f"  Negative: {prob_negative:.4f} ({num_negatives}/{total_negatives})")

    sampled_positives = 0
    sampled_negatives = 0

    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:

        for line in f_in:
            is_positive, passes = has_evidence(line, categories, attributes)
            if not passes:
                continue

            # Sample based on type
            if is_positive:
                if random.random() < prob_positive:
                    f_out.write(line)
                    sampled_positives += 1
            else:
                if random.random() < prob_negative:
                    f_out.write(line)
                    sampled_negatives += 1

    print(f"\nSampled:")
    print(f"  Positives: {sampled_positives} (target: {num_positives})")
    print(f"  Negatives: {sampled_negatives} (target: {num_negatives})")
    print(f"  Total: {sampled_positives + sampled_negatives}")
    print(f"  Positive ratio: {sampled_positives / (sampled_positives + sampled_negatives):.2%}")


def main():
    parser = argparse.ArgumentParser(
        description='Create balanced subsets'
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing train/eval/test splits')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for balanced subset files')
    parser.add_argument('--num_train', type=int, default=10000,
                        help='Total number of training examples')
    parser.add_argument('--num_eval', type=int, default=1000,
                        help='Total number of evaluation examples')
    parser.add_argument('--num_test', type=int, default=1000,
                        help='Total number of test examples')
    parser.add_argument('--positive_ratio', type=float, default=0.8,
                        help='Ratio of positive examples (default: 0.8 = 80%%)')
    parser.add_argument('--categories', nargs='+', default=None,
                        help='Filter by categories (e.g., --categories Shirts Shorts)')
    parser.add_argument('--attributes', nargs='+', default=None,
                        help='Filter by attributes (e.g., --attributes Color Material)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Positive ratio: {args.positive_ratio:.0%}")
    print(f"Random seed: {args.seed}")

    if args.categories:
        print(f"Category filter: {', '.join(args.categories)}")
    else:
        print("Category filter: None (all categories)")

    if args.attributes:
        print(f"Attribute filter: {', '.join(args.attributes)}")
    else:
        print("Attribute filter: None (all attributes)")


    # Create balanced subsets for each split
    for split, total_examples in [
        ('train', args.num_train),
        ('eval', args.num_eval),
        ('test', args.num_test)
    ]:
        input_file = input_dir / f'{split}.jsonl'
        output_file = output_dir / f'{split}.jsonl'

        if input_file.exists():
            print(f"Processing {split}...")

            # Calculate target counts
            num_positives = int(total_examples * args.positive_ratio)
            num_negatives = total_examples - num_positives

            create_balanced_subset(
                input_file,
                output_file,
                num_positives,
                num_negatives,
                categories=args.categories,
                attributes=args.attributes,
                seed=args.seed
            )
        else:
            print(f"\nWarning: {input_file} not found, skipping...")

    print(f"Balanced subset creation completed!")
    print(f"Files saved to: {output_dir}")


if __name__ == '__main__':
    main()
