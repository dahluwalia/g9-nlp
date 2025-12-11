import json
from pathlib import Path
from collections import defaultdict, Counter
import copy
from tqdm import tqdm

def main():
    print("Running MAVE data splitter")
    print("=" * 50)
    DATA_DIR = Path("mave-data")
    OUTPUT_DIR = DATA_DIR / "splits"

    files_to_process = {
        "positives": DATA_DIR / "mave_positives.jsonl",
        "negatives": DATA_DIR / "mave_negatives.jsonl"
    }

    # TEST MODE: Start with small subset
    TEST_MODE = False
    MAX_LINES = 10000 if TEST_MODE else None

    for file_type, input_file in files_to_process.items():
        print(f"Processing {file_type}...")

        if not input_file.exists():
            print(f"{input_file} not found, skipping...")
            continue

        # Create separate output dirs for positives and negatives
        output_subdir = OUTPUT_DIR / file_type

        # Run the main pipeline
        stats = process_file(
            input_file=input_file,
            output_dir=output_subdir,
            max_lines=MAX_LINES,
            method="PRODUCT" 
        )

    combine_positives_negatives(OUTPUT_DIR)

def inspect_data(input_file, num_examples=5):
    print(f"Inspecting first {num_examples} examples")
    print("=" * 50)
    with open(input_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= num_examples:
                break

            example = json.loads(line)
            # if len(example["attributes"]) < 2:
            #     continue
            print(f"--- Example {i+1} ---")
            print(f"Product ID: {example["id"]}")
            print(f"Category:  {example["category"]}")
            print(f"Number of paragraphs: {len(example["paragraphs"])}")
            print(f"Number of attributes: {len(example["attributes"])}")

            para_sources = [p["source"] for p in example["paragraphs"]]
            print(f"Paragraph sources: {Counter(para_sources)}")

            print("Attributes")
            for attr in example["attributes"]:
                num_evidences = len(attr.get("evidences", []))
                print(f"  -  {attr["key"]}: {num_evidences} evidence(s)")

                if attr.get("evidences"):
                    ev = attr["evidences"][0]
                    para_text = example["paragraphs"][ev["pid"]]["text"]
                    value = para_text[ev["begin"]:ev["end"]]
                    print(f"      Value: '{value}'")
    print(f"\n" + "="*50)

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
    
def assign_split(example, method="PRODUCT", ratios=[8, 1, 1]):
    """
    Deterministically assign example to train/eval/test split.
    Uses same hashing logic as original MAVE code.
    
    Args:
        example: Flattened example dict
        method: 'PRODUCT' (hash on paragraphs) or 'PRODUCT_ATTRIBUTE_KEY' (hash on paragraphs+attribute)
        ratios: [train, eval, test] ratio (default: [8, 1, 1] = 80/10/10%)
    
    Returns:
        'train', 'eval', or 'test'
    """

    if method == "PRODUCT":
        # Hash based on product paragraphs only
        feature = json.dumps(example["paragraphs"], sort_keys=True)
    
    elif method == "PRODUCT_ATTRIBUTE_KEY":
        # Hash based on product + attribute
        # Different attributes of same product can go to different splits
        feature = json.dumps({
            "paragraphs": example["paragraphs"],
            "attribute_key": example["attributes"][0]["key"]
        }, sort_keys=True)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Hash using same logic as original code (sum of UTF-8 bytes)
    feature_bytes = feature.encode("utf-8")
    hash_value = sum(feature_bytes)

    # Determine bucket using modulo
    total_ratio = sum(ratios)
    bucket = hash_value % total_ratio

    # Assign to split based on bucket
    cumulative = 0
    splits = ["train", "eval", "test"]

    for i, ratio in enumerate(ratios):
        cumulative += ratio
        if bucket < cumulative:
            return splits[i]
    
    # Fallback (should never reach here)
    return splits[-1]

def process_file(input_file, output_dir, max_lines=None, method="PRODUCT"):
    """
    Main processing pipeline: Read → Flatten → Split → Write
    
    Args:
        input_file: Path to input JSONL file
        output_dir: Directory to write split files
        max_lines: Maximum lines to process (None = all)
        method: Splitting method ('PRODUCT' or 'PRODUCT_ATTRIBUTE_KEY')
    """
    print(f"\n Processing file: {input_file}")
    print("=" * 50)

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define output files
    output_files = {
        "train": output_dir / "train.jsonl",
        "eval": output_dir / "eval.jsonl",
        "test": output_dir / "test.jsonl"
    }

    # Open all output files
    file_handles = {
        split: open(path, "w", encoding="utf-8")
        for split, path in output_files.items()
    }

    # Statistics
    stats = {
        "input_lines": 0,
        "output_examples": 0,
        "train": 0,
        "eval": 0,
        "test": 0
    }

    try:
        # Count total lines for progress bar
        print("Counting total lines...")
        with open(input_file, "r", encoding="utf-8") as f:
            total_lines = sum(1 for _ in f)
        
        if max_lines:
            total_lines = min(total_lines, max_lines)
        print(f"    Will process {total_lines:,} lines")

        # Process file with progress bar
        print("\nProcessing...")
        with open(input_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(tqdm(f, total=total_lines, desc="Processing")):
                if max_lines and line_num >= max_lines:
                    break
            
                # Parse JSON
                try:
                    example = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"\n Error parsing line {line_num}: {e}")
                    continue

                stats["input_lines"] += 1

                # Flatten attributes
                flattened = flatten_attributes(example)

                # Process each flattened example
                for flat_ex in flattened:
                    # Assign to split
                    split = assign_split(flat_ex, method=method)

                    # Write to appropriate file
                    file_handles[split].write(json.dumps(flat_ex) + "\n")

                    # Update stats
                    stats["output_examples"] += 1
                    stats[split] += 1
    finally:
        # Close all files
        for fh in file_handles.values():
            fh.close()
    
    # Print results
    print(f"\nStatistics:")
    print(f"    Input lines:        {stats['input_lines']:,}")
    print(f"    Output examples:    {stats['output_examples']:,}")
    print(f"    Expansion ratio:    {stats['output_examples']/stats['input_lines']:.2f}x")

    print(f"\nOutput files:")
    for split in ["train", "eval", "test"]:
        count = stats[split]
        percentage = (count / stats["output_examples"] * 100) if stats["output_examples"] > 0 else 0
        size_mb = output_files[split].stat().st_size / (1024 * 1024)
        print(f"    {split:5s}: {count:8,} examples ({percentage:5.1f}%) - {size_mb:6.1f} MB")
        print(f"           {output_files[split]}")
    
    return stats

def combine_positives_negatives(output_dir):
    """
    Combine positives and negatives into single train/eval/test files.
    Combined data is used for training
    """
    print("\nCombining positives and negatives...")
    print("=" * 50)

    output_dir = Path(output_dir)
    pos_dir = output_dir / "positives"
    neg_dir = output_dir / "negatives"
    combined_dir = output_dir / "combined"

    combined_dir.mkdir(exist_ok=True)

    for split in ["train", "eval", "test"]:
        print(f"    Combining {split}...")
        filename = f"{split}.jsonl"

        pos_file = pos_dir / filename
        neg_file = neg_dir / filename
        out_file = combined_dir / filename

        count = 0
        with open(out_file, "w", encoding="utf-8") as out_f:
            # Write positives
            if pos_file.exists():
                with open(pos_file, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        count += 1
            
            # Write negatives
            if neg_file.exists():
                with open(neg_file, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        out_f.write(line)
                        count += 1
        size_mb = out_file.stat().st_size / (1024 * 1024)
        print(f"        {split}.jsonl: {count:,} examples ({size_mb:.1f} MB)")
    print(f"\nCombined files in {combined_dir}")
    print("=" * 50)

if __name__ == "__main__":
    main()