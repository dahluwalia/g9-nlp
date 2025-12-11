"""
Generate synthetic MAVE samples for rare attributes.

This script generates 500 synthetic examples each for Baby Department and Dance Shoe Style
using GPT-4 with context-aware few-shot prompting.
"""
import json
import os
import asyncio
from pathlib import Path
from collections import Counter
from openai import AsyncOpenAI

# Configuration
TRAIN_FILE = 'data/mave_shoes_small/train.jsonl'
OUTPUT_FILE = 'data/synthetic/train.jsonl'
TARGET_ATTRS = ['Baby Department', 'Dance Shoe Style']
NUM_EXAMPLES = 10  # Examples to extract per attribute
SAMPLES_PER_ATTR = 500  # Samples to generate per attribute
MODEL = "gpt-4o"
MAX_CONCURRENT = 10

# API key - set OPENAI_API_KEY environment variable
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("Please set OPENAI_API_KEY environment variable")

async_client = AsyncOpenAI(api_key=API_KEY)


def extract_attribute_examples(data_file, target_attrs, num_examples=10):
    """
    Extract examples containing target attributes.

    Returns:
        dict: {attribute: {'examples': [...], 'co_occurring': Counter(...)}}
    """
    results = {attr: {'examples': [], 'co_occurring': Counter()} for attr in target_attrs}

    with open(data_file, 'r') as f:
        for line in f:
            if not line.strip():
                continue

            sample = json.loads(line)
            tokens = sample['tokens']
            labels = sample['labels']

            # Find which target attributes are in this sample
            present_attrs = set()
            for label in labels:
                if label != 'O':
                    attr = label[2:]  # Remove B- or I-
                    present_attrs.add(attr)

            # Check if any target attribute is present
            for target_attr in target_attrs:
                if target_attr in present_attrs:
                    # Count co-occurring attributes
                    for attr in present_attrs:
                        if attr != target_attr:
                            results[target_attr]['co_occurring'][attr] += 1

                    # Add example if we need more
                    if len(results[target_attr]['examples']) < num_examples:
                        results[target_attr]['examples'].append({
                            'id': sample.get('id', ''),
                            'tokens': tokens,
                            'labels': labels
                        })

    return results


def create_fewshot_prompt(target_attr, examples, co_occurring_attrs):
    """
    Create a few-shot prompt for GPT to generate synthetic data.
    Only includes target attribute + top 3 co-occurring attributes.
    """
    # Get top 3 co-occurring attributes
    top_3_cooccur = [attr for attr, _ in co_occurring_attrs.most_common(3)]

    # Build attribute list (target + top 3)
    relevant_attributes = [target_attr] + top_3_cooccur
    attr_list = "\n".join([f"- {attr}" for attr in relevant_attributes])

    # Build few-shot examples in JSON format
    fewshot_examples = []
    for i, ex in enumerate(examples[:5], 1):  # Use first 5 examples
        example_json = {
            "tokens": ex['tokens'],
            "labels": ex['labels']
        }
        fewshot_examples.append(f"Example {i}:\n{json.dumps(example_json, indent=2)}")

    fewshot_str = "\n\n".join(fewshot_examples)

    prompt = f"""You are generating realistic shoe product descriptions with BIO labels for Named Entity Recognition.

**Task**: Generate a product description that contains the "{target_attr}" attribute. Label ALL present attributes in the description, not just the target attribute.

**Relevant Attributes** (USE THE EXACT FULL NAME including spaces):
{attr_list}

**BIO Tagging Format**:
- B-{{attribute}}: Beginning of an attribute value
- I-{{attribute}}: Inside/continuation of an attribute value
- O: Outside (not part of any attribute)

**CRITICAL**: Use the EXACT FULL attribute name in labels, including ALL words and spaces.
For example:
- CORRECT: "B-Baby Department" (full name with space)
- WRONG: "B-Baby" (incomplete)
- CORRECT: "B-Dance Shoe Style" (full name with spaces)
- WRONG: "B-Dance" (incomplete)

**Real Examples from Training Data (JSON format)**:

{fewshot_str}

**Your Task**:
Generate a NEW realistic shoe product description (5-15 words) that:
1. Contains the "{target_attr}" attribute
2. May contain other relevant attributes from the list above
3. Sounds like a real e-commerce product title
4. Provide BOTH the tokens array and labels array for ALL attributes
5. Use the EXACT FULL attribute names in labels (including all words and spaces)

**IMPORTANT**: Return ONLY a valid JSON object with this exact format:
{{
  "tokens": ["word1", "word2", ...],
  "labels": ["label1", "label2", ...]
}}

Do not include any other text. Generate ONE example now:"""

    return prompt


async def generate_synthetic_sample_async(async_client, prompt, model="gpt-4o", semaphore=None):
    """
    Generate one synthetic sample using GPT asynchronously.

    Args:
        async_client: AsyncOpenAI client
        prompt: Generation prompt
        model: Model name
        semaphore: asyncio.Semaphore for rate limiting

    Returns:
        dict: {'response': str, 'success': bool}
    """
    if semaphore:
        async with semaphore:
            return await _generate_one(async_client, prompt, model)
    else:
        return await _generate_one(async_client, prompt, model)


async def _generate_one(async_client, prompt, model):
    """Internal function to make one API call."""
    try:
        response = await async_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a data generator for training Named Entity Recognition models on shoe product data. Return ONLY valid JSON."},
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=500,
            temperature=0.9,
            response_format={"type": "json_object"}
        )

        text = response.choices[0].message.content.strip()
        return {'response': text, 'success': True}

    except Exception as e:
        return {'response': str(e), 'success': False}


async def generate_batch_async(async_client, prompts, model="gpt-4o", max_concurrent=10):
    """
    Generate multiple samples concurrently.

    Args:
        async_client: AsyncOpenAI client
        prompts: List of prompts
        model: Model name
        max_concurrent: Maximum concurrent API calls

    Returns:
        list: List of response dicts
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [generate_synthetic_sample_async(async_client, prompt, model, semaphore) for prompt in prompts]
    results = await asyncio.gather(*tasks)
    return results


def parse_response(response_text):
    """
    Parse GPT response into structured sample.

    Returns:
        dict or None: {'tokens': [...], 'labels': [...]} or None if parsing failed
    """
    try:
        data = json.loads(response_text)

        # Validate structure
        if 'tokens' not in data or 'labels' not in data:
            return None

        tokens = data['tokens']
        labels = data['labels']

        # Validate types
        if not isinstance(tokens, list) or not isinstance(labels, list):
            return None

        # Validate lengths match
        if len(tokens) != len(labels):
            return None

        if len(tokens) < 3:  # At least 3 words
            return None

        return {'tokens': tokens, 'labels': labels}

    except Exception:
        return None


async def main():
    """Main generation workflow."""
    print("="*80)
    print("SYNTHETIC DATA GENERATION FOR MAVE SHOES")
    print("="*80)
    print(f"Model: {MODEL}")
    print(f"Target: {SAMPLES_PER_ATTR} samples per attribute")
    print(f"Max concurrent requests: {MAX_CONCURRENT}")
    print(f"Attributes: {TARGET_ATTRS}\n")

    # Extract examples from training data
    print("Extracting examples from training data...")
    examples_data = extract_attribute_examples(TRAIN_FILE, TARGET_ATTRS, NUM_EXAMPLES)

    for attr in TARGET_ATTRS:
        num_examples = len(examples_data[attr]['examples'])
        print(f"  {attr}: {num_examples} examples found")
        if num_examples > 0:
            print(f"    Top 3 co-occurring: {[a for a, _ in examples_data[attr]['co_occurring'].most_common(3)]}")

    print()

    # Generate synthetic data
    all_synthetic_samples = []
    sample_id = 0

    for attr in TARGET_ATTRS:
        if not examples_data[attr]['examples']:
            print(f"Warning: Skipping {attr} - no examples found\n")
            continue

        print(f"\n{attr}:")
        print("-"*80)

        # Create prompt template
        prompt_template = create_fewshot_prompt(
            attr,
            examples_data[attr]['examples'],
            examples_data[attr]['co_occurring']
        )

        # Create list of prompts
        prompts = [prompt_template for _ in range(SAMPLES_PER_ATTR)]

        # Generate concurrently in batches
        print(f"Generating {SAMPLES_PER_ATTR} samples concurrently...")
        batch_size = 100
        attr_samples = []

        for i in range(0, SAMPLES_PER_ATTR, batch_size):
            batch_prompts = prompts[i:i+batch_size]
            batch_num = i // batch_size + 1
            total_batches = (SAMPLES_PER_ATTR + batch_size - 1) // batch_size

            print(f"  Batch {batch_num}/{total_batches} ({len(batch_prompts)} samples)...", end=' ', flush=True)

            # Run async batch
            results = await generate_batch_async(async_client, batch_prompts, MODEL, max_concurrent=MAX_CONCURRENT)

            # Parse results
            for result in results:
                if result['success']:
                    parsed = parse_response(result['response'])
                    if parsed:
                        parsed['id'] = f"synthetic_{attr.replace(' ', '_')}_{sample_id}"
                        sample_id += 1
                        attr_samples.append(parsed)

            successful = len([r for r in results if r['success']])
            parsed_count = len(attr_samples) - (i if i < len(attr_samples) else len(attr_samples))
            print(f"OK ({successful}/{len(batch_prompts)} API success, {parsed_count} parsed)")

        print(f"\nTotal valid samples for {attr}: {len(attr_samples)}")
        all_synthetic_samples.extend(attr_samples)

    # Save synthetic data
    print(f"\n{'='*80}")
    print("SAVING SYNTHETIC DATA")
    print("="*80)

    output_path = Path(OUTPUT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for sample in all_synthetic_samples:
            f.write(json.dumps(sample) + '\n')

    print(f"Total synthetic samples: {len(all_synthetic_samples)}")
    print(f"Saved to: {output_path}")

    # Show statistics
    print(f"\nAttribute coverage:")
    synthetic_attr_counts = Counter()
    for sample in all_synthetic_samples:
        attrs_in_sample = set()
        for label in sample['labels']:
            if label != 'O':
                attr = label[2:]
                attrs_in_sample.add(attr)
        for attr in attrs_in_sample:
            synthetic_attr_counts[attr] += 1

    for attr, count in synthetic_attr_counts.most_common():
        print(f"  {attr}: {count}")

    print(f"\nDone! Generated {len(all_synthetic_samples)} synthetic samples.")


if __name__ == "__main__":
    asyncio.run(main())
