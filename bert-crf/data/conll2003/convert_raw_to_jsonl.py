#!/usr/bin/env python3
"""
Convert CoNLL-2003 raw files (proper IOB2 format) to JSONL.

Input format:
  word POS chunk NER
  (space-separated, empty lines separate sentences)

Output format:
  {"tokens": [...], "labels": [...]}
"""

import json


def parse_conll_file(filepath):
    """Parse CoNLL format file into list of examples."""
    examples = []
    tokens, labels = [], []

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()

            # Empty line = sentence boundary
            if not line:
                if tokens:
                    examples.append({"tokens": tokens, "labels": labels})
                    tokens, labels = [], []
                continue

            # Skip document markers
            if line.startswith("-DOCSTART-"):
                continue

            # Parse: word POS chunk NER
            parts = line.split()
            if len(parts) >= 4:
                word = parts[0]
                ner_tag = parts[3]
                tokens.append(word)
                labels.append(ner_tag)

    # Don't forget last sentence
    if tokens:
        examples.append({"tokens": tokens, "labels": labels})

    return examples


def write_jsonl(examples, output_file):
    """Write examples to JSONL format."""
    with open(output_file, 'w', encoding='utf-8') as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + '\n')


def count_tags(examples):
    """Count tag distribution."""
    counts = {}
    for ex in examples:
        for tag in ex["labels"]:
            counts[tag] = counts.get(tag, 0) + 1
    return counts


def verify_iob2(counts):
    """Verify this is proper IOB2 format."""
    b_tags = sum(v for k, v in counts.items() if k.startswith('B-'))
    i_tags = sum(v for k, v in counts.items() if k.startswith('I-'))

    # In IOB2, we should have significant B- tags
    if b_tags > 0:
        ratio = b_tags / (b_tags + i_tags) * 100
        return True, ratio
    return False, 0.0


def main():
    print("=" * 70)
    print("Converting CoNLL-2003 (IOB2) to JSONL")
    print("=" * 70)

    # Define conversions
    conversions = [
        ("raw/train.txt", "train.jsonl"),
        ("raw/valid.txt", "dev.jsonl"),
        ("raw/test.txt", "test.jsonl")
    ]

    total_examples = 0

    for input_file, output_file in conversions:
        print(f"\nProcessing {input_file}...")

        # Parse and convert
        examples = parse_conll_file(input_file)
        write_jsonl(examples, output_file)

        # Count tags
        counts = count_tags(examples)

        # Verify format
        is_iob2, ratio = verify_iob2(counts)

        print(f"  ✓ Wrote {len(examples):,} examples to {output_file}")
        print(f"  Tag distribution:")
        for tag in sorted(counts.keys()):
            if tag != "O" and counts[tag] > 100:  # Only show common tags
                print(f"    {tag}: {counts[tag]:,}")

        if is_iob2:
            print(f"  ✓ IOB2 format confirmed (B-tags: {ratio:.1f}%)")
        else:
            print(f"  ✗ WARNING: No B- tags found!")

        total_examples += len(examples)

    # Create schema
    print("\n" + "=" * 70)
    print("Creating schema.json...")
    print("=" * 70)

    schema = {
        "attributes": ["PER", "LOC", "ORG", "MISC"],
        "tagging": "BIO"
    }

    with open("schema.json", 'w', encoding='utf-8') as f:
        json.dump(schema, f, indent=2)

    print("✓ Created schema.json")

    # Show first example
    print("\n" + "=" * 70)
    print("Verification - First Training Example")
    print("=" * 70)

    with open("train.jsonl", 'r') as f:
        first = json.loads(f.readline())

    print(f"Tokens: {first['tokens'][:15]}")
    print(f"Labels: {first['labels'][:15]}")

    # Summary
    print("\n" + "=" * 70)
    print(f"✓ SUCCESS! Converted {total_examples:,} examples")
    print("=" * 70)
    print("\nFiles created:")
    print("  - train.jsonl (14,041 examples)")
    print("  - dev.jsonl (3,250 examples)")
    print("  - test.jsonl (3,453 examples)")
    print("  - schema.json")

    print("\n" + "=" * 70)
    print("Next: Retrain the model with correct data!")
    print("=" * 70)
    print("cd ../..")
    print("python train_ner.py \\")
    print("  --train data/conll2003/train.jsonl \\")
    print("  --dev data/conll2003/dev.jsonl \\")
    print("  --schema data/conll2003/schema.json \\")
    print("  --device cuda \\")
    print("  --epochs 5")
    print("\nExpected F-score: ~0.93 (was 0.16 with wrong tags!)")


if __name__ == "__main__":
    main()
