import argparse
import json
import copy
from pathlib import Path
from tqdm import tqdm


def flatten_attributes(json_example):
    """
    Convert one example with N attributes into N separate examples.
    Each output example has the same product info but only one attribute.

    Args:
        json_example: Dict with 'id', 'category', 'paragraphs', 'attributes'

    Returns:
        List of examples, one per attribute
    """
    flattened = []

    for attribute in json_example["attributes"]:
        new_example = {
            "id": json_example["id"],
            "category": json_example["category"],
            "paragraphs": copy.deepcopy(json_example["paragraphs"]),
            "attributes": [attribute]
        }
        flattened.append(new_example)

    return flattened


def flatten_and_write(input_file, output_file, max_lines=None):
    """
    Flatten MAVE dataset and write to output file.

    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSONL file
        max_lines: Maximum input lines to process (None = all)

    Returns:
        Dict with processing statistics
    """
    input_file = Path(input_file)
    output_file = Path(output_file)

    # Create output directory if needed
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Statistics
    stats = {
        "input_lines": 0,
        "output_examples": 0,
        "skipped_lines": 0
    }

    # Count total lines for progress bar
    with open(input_file, "r", encoding="utf-8") as f:
        total_lines = sum(1 for _ in f)

    if max_lines:
        total_lines = min(total_lines, max_lines)

    print(f"Will process {total_lines:,} lines\n")

    # Process file
    print("Processing...")
    with open(input_file, "r", encoding="utf-8") as f_in, \
         open(output_file, "w", encoding="utf-8") as f_out:

        for line_num, line in enumerate(tqdm(f_in, total=total_lines, desc="Flattening")):
            # Stop if max_lines reached
            if max_lines and line_num >= max_lines:
                break

            # Parse JSON
            try:
                example = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"\nWarning: Error parsing line {line_num + 1}: {e}")
                stats["skipped_lines"] += 1
                continue

            stats["input_lines"] += 1

            # Flatten attributes
            flattened = flatten_attributes(example)

            # Write each flattened example immediately (streaming)
            for flat_ex in flattened:
                f_out.write(json.dumps(flat_ex) + "\n")
                stats["output_examples"] += 1

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Flatten MAVE dataset: convert multi-attribute examples into single-attribute examples'
    )

    parser.add_argument('--input', type=str, required=True,
                        help='Input JSONL file path')
    parser.add_argument('--output', type=str, required=True,
                        help='Output JSONL file path')
    parser.add_argument('--max_lines', type=int, default=None,
                        help='Maximum number of input lines to process (default: all)')

    args = parser.parse_args()

    print(f"Input file:  {args.input}")
    print(f"Output file: {args.output}")
    if args.max_lines:
        print(f"Max lines:   {args.max_lines:,}")
    print()

    # Check input file exists
    if not Path(args.input).exists():
        print(f"Error: Input file '{args.input}' not found!")
        return 1

    # Process file
    stats = flatten_and_write(
        input_file=args.input,
        output_file=args.output,
        max_lines=args.max_lines
    )

    # Print results
    print(f"\nStatistics:")
    print(f"  Input lines:       {stats['input_lines']:>8,}")
    print(f"  Output examples:   {stats['output_examples']:>8,}")
    print(f"  Skipped lines:     {stats['skipped_lines']:>8,}")

    if stats['input_lines'] > 0:
        expansion = stats['output_examples'] / stats['input_lines']
        print(f"  Expansion ratio:   {expansion:>8.2f}x")

    # File size
    output_path = Path(args.output)
    if output_path.exists():
        size_mb = output_path.stat().st_size / (1024 * 1024)
        print(f"\nOutput file size:  {size_mb:.1f} MB")
        print(f"Output file:       {output_path}")

    return 0


if __name__ == '__main__':
    exit(main())
