"""Count attribute occurrences in MAVE shoes training set."""
import json
from collections import Counter

train_file = 'data/mave_shoes_small/train.jsonl'

print("="*80)
print("MAVE SHOES ATTRIBUTE ANALYSIS")
print("="*80)

# Count attributes per sample and total
attribute_counts = Counter()
samples_with_attribute = Counter()
total_samples = 0

with open(train_file, 'r') as f:
    for line in f:
        if not line.strip():
            continue

        sample = json.loads(line)
        total_samples += 1

        # Find which attributes are in this sample
        attributes_in_sample = set()
        for label in sample['labels']:
            if label.startswith('B-'):
                attribute_type = label[2:]
                attribute_counts[attribute_type] += 1
                attributes_in_sample.add(attribute_type)

        # Count samples containing each attribute
        for attribute in attributes_in_sample:
            samples_with_attribute[attribute] += 1

print(f"\nTotal training samples: {total_samples:,}")
print(f"\nAttribute occurrences (how many times B-tag appears):")
print(f"{'Attribute':<30} {'Count':>8} {'Samples':>8} {'% Coverage':>12}")
print("-"*80)

for attribute, count in attribute_counts.most_common():
    samples = samples_with_attribute[attribute]
    pct = 100 * samples / total_samples
    print(f"{attribute:<30} {count:>8,} {samples:>8,} {pct:>11.2f}%")

print("\n" + "="*80)
print("ATTRIBUTES SORTED BY RARITY (fewest samples)")
print("="*80)

sorted_by_samples = sorted(samples_with_attribute.items(), key=lambda x: x[1])
for attribute, samples in sorted_by_samples:
    count = attribute_counts[attribute]
    pct = 100 * samples / total_samples
    print(f"{attribute:<30} {count:>6,} entities in {samples:>6,} samples ({pct:>5.2f}%)")

print("\n" + "="*80)
print("RECOMMENDATIONS FOR SYNTHETIC AUGMENTATION")
print("="*80)

# Recommend attributes with < 1% sample coverage
rare_threshold = 0.01 * total_samples
print(f"\n🎯 RARE ATTRIBUTES (appearing in < 1% of samples, < {rare_threshold:.0f} samples):")
rare_attrs = []
for attribute, samples in sorted_by_samples:
    if samples < rare_threshold:
        count = attribute_counts[attribute]
        pct = 100 * samples / total_samples
        rare_attrs.append(attribute)
        print(f"  • {attribute:<30} {count:>5,} entities in {samples:>5,} samples ({pct:.3f}%)")

# Show medium rare (1-5% coverage)
medium_threshold = 0.05 * total_samples
print(f"\n⚠️  MEDIUM-RARE ATTRIBUTES (1-5% coverage, {rare_threshold:.0f}-{medium_threshold:.0f} samples):")
for attribute, samples in sorted_by_samples:
    if rare_threshold <= samples < medium_threshold:
        count = attribute_counts[attribute]
        pct = 100 * samples / total_samples
        print(f"  • {attribute:<30} {count:>5,} entities in {samples:>5,} samples ({pct:.2f}%)")

print(f"\n✅ Already augmented: Baby Department, Dance Shoe Style")
print(f"\n💡 Consider generating synthetic data for the rare/medium-rare attributes above!")
