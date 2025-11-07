#!/usr/bin/env python3
"""
Clean text fields in a JSONL file using the cleaning functions.

Usage:
    python clean_jsonl.py input.jsonl output.jsonl --fields reviewText summary
"""
import argparse
import json
import sys
from pathlib import Path

# Add the script's directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent))

from cleaning import _clean_text


def clean_jsonl_file(
    input_path: str,
    output_path: str,
    text_fields: list,
    verbose: bool = True
):
    """
    Clean text fields in a JSONL file.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output JSONL file
        text_fields: List of field names to clean
        verbose: Print progress if True
    """
    cleaned_count = 0
    total_count = 0

    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        for line_num, line in enumerate(infile, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                total_count += 1

                # Clean specified text fields
                for field in text_fields:
                    if field in record and record[field]:
                        original = record[field]
                        cleaned = _clean_text(str(original))
                        record[field] = cleaned
                        if original != cleaned:
                            cleaned_count += 1

                # Write cleaned record
                outfile.write(json.dumps(record, ensure_ascii=False) + '\n')

                if verbose and line_num % 1000 == 0:
                    print(f"Processed {line_num:,} lines...", end='\r')

            except json.JSONDecodeError as e:
                print(f"\nWarning: Skipping invalid JSON on line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"\nWarning: Error processing line {line_num}: {e}")
                continue

    if verbose:
        print(f"\nCompleted!")
        print(f"Total records: {total_count:,}")
        print(f"Records with cleaned text: {cleaned_count:,}")
        print(f"Output written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Clean text fields in a JSONL file"
    )
    parser.add_argument(
        'input',
        help='Input JSONL file path'
    )
    parser.add_argument(
        'output',
        help='Output JSONL file path'
    )
    parser.add_argument(
        '--fields',
        nargs='+',
        default=['reviewText', 'summary'],
        help='Text fields to clean (default: reviewText summary)'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress progress output'
    )

    args = parser.parse_args()

    # Validate input file exists
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    # Clean the file
    clean_jsonl_file(
        args.input,
        args.output,
        args.fields,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()

