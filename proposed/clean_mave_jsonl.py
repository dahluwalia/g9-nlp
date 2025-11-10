#!/usr/bin/env python3
"""
Clean MAVE dataset JSONL file using the cleaning functions.

The MAVE format should have:
- id: product id
- category: category name
- paragraphs: list of {"text": "...", "source": "..."}
- attributes: list of {"key": "...", "evidences": [...]}

Usage:
    python clean_mave_jsonl.py input.jsonl output.jsonl
"""
import argparse
import json
import sys
from pathlib import Path
from tqdm import tqdm

# Add the script's directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent))

from cleaning import clean_mave  # noqa: E402


def clean_mave_jsonl_file(
    input_path: str,
    output_path: str,
    verbose: bool = True
):
    """
    Clean MAVE format JSONL file.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output JSONL file
        verbose: Print progress if True
    """
    cleaned_count = 0
    total_count = 0
    error_count = 0

    # First, count total lines for progress bar
    if verbose:
        print("Counting lines in input file...")
        with open(input_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
        print(f"Found {total_lines:,} lines. Starting cleaning...\n")
    else:
        total_lines = None

    with open(input_path, 'r', encoding='utf-8') as infile, \
         open(output_path, 'w', encoding='utf-8') as outfile:

        # Create progress bar
        pbar = tqdm(
            infile,
            total=total_lines,
            desc="Cleaning",
            unit="lines",
            disable=not verbose
        )

        for line_num, line in enumerate(pbar, 1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
                total_count += 1

                # Clean the MAVE record
                cleaned_record = clean_mave(record)

                # Write cleaned record
                outfile.write(
                    json.dumps(cleaned_record, ensure_ascii=False) + '\n'
                )

                # Check if anything was actually cleaned
                if record != cleaned_record:
                    cleaned_count += 1

                # Update progress bar description
                if verbose:
                    pbar.set_postfix({
                        'cleaned': cleaned_count,
                        'errors': error_count
                    })

            except json.JSONDecodeError as e:
                error_count += 1
                if verbose:
                    pbar.write(
                        f"Warning: Skipping invalid JSON on line "
                        f"{line_num}: {e}"
                    )
                continue
            except Exception as e:
                error_count += 1
                if verbose:
                    pbar.write(
                        f"Warning: Error processing line {line_num}: {e}"
                    )
                continue

        pbar.close()

    if verbose:
        print("\nCompleted!")
        print(f"Total records processed: {total_count:,}")
        print(f"Records with cleaned text: {cleaned_count:,}")
        print(f"Errors encountered: {error_count:,}")
        print(f"Output written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Clean MAVE format JSONL file"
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
    clean_mave_jsonl_file(
        args.input,
        args.output,
        verbose=not args.quiet
    )


if __name__ == '__main__':
    main()

