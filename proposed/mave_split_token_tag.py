#!/usr/bin/env python3
"""
This script will be used on mave_positives_labels.jsonl and mave_negatives_labels.jsonl to split the data into tokens and tags.

It will create output files:
- mave_positives_labels_tokens.jsonl
- mave_negatives_labels_tokens.jsonl

The input file contains jsonl lines with these important fields:
- id: str (product id)
- category: str
- paragraphs: List[str] or List[Dict]
- attributes: List[Dict] with evidences containing pid, begin, end

The output files will contain jsonl lines (ONE PER PARAGRAPH) with these fields:
- id: str (product id, to connect back to original record)
- category: str
- pid: int (paragraph index, to connect back to original paragraph)
- tokens: List[str]
- tags: List[str]

Processing logic:
1. Each paragraph is processed separately and becomes its own JSONL entry
2. Split paragraph by spaces to get tokens
3. For attributes, if evidence.pid matches the paragraph's pid:
   - If token is first part of value, tag B-key
   - Elif token is other part of value, tag I-key (if previous is B-key or I-key)
   - Else tag O

Example:
Input record with paragraph 0: "new ac dc-in power jack plug..."
Attribute evidence: {"key": "Type", "value": "dc-in power", "pid": 0, "begin": 7, "end": 17}
Output JSONL entry:
{
  "id": "B00...",
  "category": "laptop replacement cable",
  "pid": 0,
  "tokens": ["new", "ac", "dc-in", "power", ...],
  "tags": ["O", "O", "B-Type", "I-Type", ...]
}
"""
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm


def extract_paragraph_text(paragraph) -> str:
    """Extract text from paragraph, handling both str and dict formats."""
    if isinstance(paragraph, str):
        return paragraph
    elif isinstance(paragraph, dict) and 'text' in paragraph:
        return paragraph['text']
    else:
        return ""


def tokenize_with_positions(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
    """
    Tokenize text by spaces and return tokens with their character positions.

    Returns:
        (tokens, positions) where positions[i] = (start_char, end_char) for token i
    """
    tokens = []
    positions = []
    start = 0

    for word in text.split():
        if word:  # Skip empty strings
            end = start + len(word)
            tokens.append(word)
            positions.append((start, end))
            # Move start to after the space
            start = end + 1

    return tokens, positions


def find_tokens_in_range(
    tokens: List[str],
    positions: List[Tuple[int, int]],
    begin: int,
    end: int
) -> List[int]:
    """
    Find token indices that overlap with the character range [begin, end).

    Returns:
        List of token indices that are part of this range
    """
    token_indices = []
    for i, (token_start, token_end) in enumerate(positions):
        # Check if token overlaps with the range
        if token_start < end and token_end > begin:
            token_indices.append(i)
    return token_indices


def process_record(record: Dict) -> List[Dict]:
    """
    Process a single record to extract tokens and tags for each paragraph.
    
    Args:
        record: Input record with category, paragraphs, and attributes
        
    Returns:
        List of Dicts, one per paragraph, each with category, pid, tokens, and tags
    """
    category = record.get('category', '')
    record_id = record.get('id', '')
    paragraphs = record.get('paragraphs', [])
    attributes = record.get('attributes', [])
    
    results = []
    
    # Process each paragraph separately
    for pid, para in enumerate(paragraphs):
        text = extract_paragraph_text(para)
        if not text:
            continue
        
        # Tokenize this paragraph
        tokens, positions = tokenize_with_positions(text)
        
        if not tokens:
            continue
        
        # Initialize all tags as 'O'
        tags = ['O'] * len(tokens)
        
        # Process attributes to assign tags for this paragraph only
        for attr in attributes:
            key = attr.get('key', '')
            if not key:
                continue
                
            evidences = attr.get('evidences', [])
            for evidence in evidences:
                evidence_pid = evidence.get('pid', -1)
                begin = evidence.get('begin', -1)
                end = evidence.get('end', -1)
                
                # Only process evidences that match this paragraph's pid
                if evidence_pid != pid or begin < 0 or end < 0:
                    continue
                
                # Find tokens in this range
                token_indices = find_tokens_in_range(
                    tokens,
                    positions,
                    begin,
                    end
                )
                
                if not token_indices:
                    continue
                
                # Tag the tokens: first as B-key, rest as I-key
                for i, token_idx in enumerate(token_indices):
                    if tags[token_idx] == 'O':
                        if i == 0:
                            tags[token_idx] = f'B-{key}'
                        else:
                            # Check if previous token in sequence is B-key or I-key
                            prev_idx = token_indices[i - 1]
                            if (tags[prev_idx].startswith('B-') or
                                    tags[prev_idx].startswith('I-')):
                                tags[token_idx] = f'I-{key}'
                            else:
                                tags[token_idx] = f'B-{key}'
                    else:
                        # Token already tagged - this can happen with overlapping
                        # attributes. Keep the existing tag (first one wins)
                        pass
        
        # Create result for this paragraph
        result = {
            'id': record_id,
            'category': category,
            'pid': pid,
            'tokens': tokens,
            'tags': tags
        }
        results.append(result)
    
    return results


def process_file_chunk(lines: List[str], paragraphs_by_id: Dict[str, List] = None) -> List[Dict]:
    """
    Process a chunk of lines from the input file.
    
    Returns:
        List of Dicts, one per paragraph (not per record)
    """
    results = []
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            
            # If record doesn't have paragraphs, try to load from paragraphs_by_id
            if 'paragraphs' not in record or not record.get('paragraphs'):
                record_id = record.get('id', '')
                if record_id and paragraphs_by_id and record_id in paragraphs_by_id:
                    record['paragraphs'] = paragraphs_by_id[record_id]
                else:
                    # Skip records without paragraphs
                    continue
            
            # Process record - returns list of paragraph results
            processed_paragraphs = process_record(record)
            results.extend(processed_paragraphs)
        except (json.JSONDecodeError, KeyError, ValueError):
            # Skip invalid records
            continue
    return results


def load_paragraphs_by_id(paragraphs_file: Path) -> Dict[str, List]:
    """Load paragraphs from a file and index by product id."""
    paragraphs_by_id = {}
    if not paragraphs_file.exists():
        return paragraphs_by_id

    print(f"Loading paragraphs from {paragraphs_file}...")
    with open(paragraphs_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                record_id = record.get('id', '')
                if record_id and 'paragraphs' in record:
                    paragraphs_by_id[record_id] = record['paragraphs']
            except (json.JSONDecodeError, KeyError):
                continue

    print(f"Loaded paragraphs for {len(paragraphs_by_id):,} products")
    return paragraphs_by_id


def process_file(
    input_path: str,
    output_path: str,
    num_workers: int = None,
    chunk_size: int = 1000,
    paragraphs_file: Path = None
):
    """
    Process a JSONL file to extract tokens and tags.

    Args:
        input_path: Path to input JSONL file
        output_path: Path to output JSONL file
        num_workers: Number of parallel workers (None = auto)
        chunk_size: Number of lines to process per chunk
        paragraphs_file: Optional path to file with paragraphs (if input doesn't have them)
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    # Load paragraphs if needed
    paragraphs_by_id = {}
    if paragraphs_file:
        paragraphs_by_id = load_paragraphs_by_id(paragraphs_file)

    # Count total lines for progress bar
    print(f"Counting lines in {input_path}...")
    with open(input_path, 'r', encoding='utf-8') as f:
        total_lines = sum(1 for _ in f)
    print(f"Found {total_lines:,} lines")

    # Determine number of workers
    if num_workers is None:
        import os
        num_workers = os.cpu_count() or 1

    print(f"Processing with {num_workers} workers...")

    # Process and write with streaming
    print(f"Processing and writing to {output_path}...")

    # Open output file for streaming writes
    with open(output_path, 'w', encoding='utf-8') as outfile:
        written_count = 0

        # Note: We pass paragraphs_by_id to each chunk, but ProcessPoolExecutor
        # requires picklable data. For simplicity, we'll process sequentially
        # if paragraphs need to be loaded, otherwise use parallel processing.
        if paragraphs_by_id:
            # Sequential processing when paragraphs need to be matched
            print("Processing sequentially (matching paragraphs by id)...")
            with open(input_path, 'r', encoding='utf-8') as infile:
                chunk = []
                for line in tqdm(infile, total=total_lines, desc="Processing"):
                    chunk.append(line)
                    if len(chunk) >= chunk_size:
                        results = process_file_chunk(chunk, paragraphs_by_id)
                        # Stream write results
                        for result in results:
                            outfile.write(
                                json.dumps(result, ensure_ascii=False) + '\n'
                            )
                            written_count += 1
                        chunk = []

                # Process remaining chunk
                if chunk:
                    results = process_file_chunk(chunk, paragraphs_by_id)
                    for result in results:
                        outfile.write(
                            json.dumps(result, ensure_ascii=False) + '\n'
                        )
                        written_count += 1
        else:
            # Parallel processing when paragraphs are in the same file
            # Read all lines (needed for parallel processing)
            with open(input_path, 'r', encoding='utf-8') as infile:
                lines = infile.readlines()

            # Process in parallel chunks
            chunks = []
            for i in range(0, len(lines), chunk_size):
                chunks.append(lines[i:i + chunk_size])

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = [
                    executor.submit(process_file_chunk, chunk)
                    for chunk in chunks
                ]

                with tqdm(total=len(chunks), desc="Processing chunks") as pbar:
                    for future in as_completed(futures):
                        try:
                            results = future.result()
                            # Stream write results as they complete
                            for result in results:
                                outfile.write(
                                    json.dumps(result, ensure_ascii=False) + '\n'
                                )
                                written_count += 1
                        except Exception as e:
                            print(f"Error processing chunk: {e}")
                        finally:
                            pbar.update(1)

    print(f"Done! Wrote {written_count:,} records to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Split MAVE data into tokens and tags for NER training"
    )
    parser.add_argument(
        '--positives',
        type=str,
        default='../datasets/mave/labels/mave_positives_labels.jsonl',
        help='Path to mave_positives_labels.jsonl (or file with paragraphs)'
    )
    parser.add_argument(
        '--negatives',
        type=str,
        default='../datasets/mave/labels/mave_negatives_labels.jsonl',
        help='Path to mave_negatives_labels.jsonl (or file with paragraphs)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='../datasets/mave/new-labels',
        help='Output directory for processed files'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: auto)'
    )
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=1000,
        help='Number of lines per chunk for parallel processing'
    )
    parser.add_argument(
        '--use-reproduce-files',
        action='store_true',
        help='Use mave_positives.jsonl and mave_negatives.jsonl from reproduce/ directory (has paragraphs)'
    )
    parser.add_argument(
        '--paragraphs-file',
        type=str,
        default=None,
        help='Path to file with paragraphs (if input files are labels without paragraphs)'
    )

    args = parser.parse_args()

    # Determine input files
    if args.use_reproduce_files:
        base_dir = Path('../datasets/mave/reproduce')
        positives_path = base_dir / 'mave_positives.jsonl'
        negatives_path = base_dir / 'mave_negatives.jsonl'
        paragraphs_file = None  # Paragraphs are in the same file
    else:
        positives_path = Path(args.positives)
        negatives_path = Path(args.negatives)
        # Try to find paragraphs file if not specified
        if args.paragraphs_file:
            paragraphs_file = Path(args.paragraphs_file)
        else:
            # Check if reproduce files exist and use them for paragraphs
            reproduce_pos = Path('../datasets/mave/reproduce/mave_positives.jsonl')
            reproduce_neg = Path('../datasets/mave/reproduce/mave_negatives.jsonl')
            if reproduce_pos.exists():
                paragraphs_file = reproduce_pos  # Will try both files
            else:
                paragraphs_file = None

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process positives file
    if positives_path.exists():
        print(f"\n{'='*60}")
        print(f"Processing positives file: {positives_path}")
        print(f"{'='*60}")
        output_pos = output_dir / 'mave_positives_labels_tokens.jsonl'
        # Use corresponding paragraphs file
        para_file = paragraphs_file
        if paragraphs_file and not args.use_reproduce_files:
            # Try to use the corresponding reproduce file
            reproduce_pos = Path('../datasets/mave/reproduce/mave_positives.jsonl')
            if reproduce_pos.exists():
                para_file = reproduce_pos
        process_file(
            positives_path,
            output_pos,
            num_workers=args.workers,
            chunk_size=args.chunk_size,
            paragraphs_file=para_file
        )
    else:
        print(f"Warning: Positives file not found: {positives_path}")

    # Process negatives file
    if negatives_path.exists():
        print(f"\n{'='*60}")
        print(f"Processing negatives file: {negatives_path}")
        print(f"{'='*60}")
        output_neg = output_dir / 'mave_negatives_labels_tokens.jsonl'
        # Use corresponding paragraphs file
        para_file = paragraphs_file
        if paragraphs_file and not args.use_reproduce_files:
            # Try to use the corresponding reproduce file
            reproduce_neg = Path('../datasets/mave/reproduce/mave_negatives.jsonl')
            if reproduce_neg.exists():
                para_file = reproduce_neg
        process_file(
            negatives_path,
            output_neg,
            num_workers=args.workers,
            chunk_size=args.chunk_size,
            paragraphs_file=para_file
        )
    else:
        print(f"Warning: Negatives file not found: {negatives_path}")


if __name__ == '__main__':
    main()
