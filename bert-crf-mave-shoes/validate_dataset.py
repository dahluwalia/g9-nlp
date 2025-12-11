"""Validate the merged dataset for potential issues."""
import json
from pathlib import Path

def validate_dataset(file_path):
    """Check for issues in the dataset."""
    print(f"Validating {file_path}...")

    issues = []
    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                continue

            try:
                sample = json.loads(line)

                # Check required fields
                if 'tokens' not in sample:
                    issues.append(f"Line {line_num}: Missing 'tokens'")
                    continue
                if 'labels' not in sample:
                    issues.append(f"Line {line_num}: Missing 'labels'")
                    continue
                if 'id' not in sample:
                    issues.append(f"Line {line_num}: Missing 'id'")
                    continue

                tokens = sample['tokens']
                labels = sample['labels']

                # Check types
                if not isinstance(tokens, list):
                    issues.append(f"Line {line_num}: tokens is not a list")
                    continue
                if not isinstance(labels, list):
                    issues.append(f"Line {line_num}: labels is not a list")
                    continue

                # Check lengths match
                if len(tokens) != len(labels):
                    issues.append(f"Line {line_num}: Length mismatch - {len(tokens)} tokens vs {len(labels)} labels")
                    continue

                # Check for empty
                if len(tokens) == 0:
                    issues.append(f"Line {line_num}: Empty tokens")
                    continue

                # Check all tokens are strings
                for i, token in enumerate(tokens):
                    if not isinstance(token, str):
                        issues.append(f"Line {line_num}: Token {i} is not a string: {type(token)}")
                        break

                # Check all labels are strings
                for i, label in enumerate(labels):
                    if not isinstance(label, str):
                        issues.append(f"Line {line_num}: Label {i} is not a string: {type(label)}")
                        break

            except json.JSONDecodeError as e:
                issues.append(f"Line {line_num}: JSON decode error - {e}")

    if issues:
        print(f"\n❌ Found {len(issues)} issues:")
        for issue in issues[:20]:  # Show first 20
            print(f"  {issue}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")
    else:
        print("✓ No issues found!")

    return len(issues) == 0

if __name__ == '__main__':
    validate_dataset('data/mave_shoes_small_finetune/train.jsonl')
