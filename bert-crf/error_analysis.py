"""
Error analysis script for BERT-CRF NER model.
Extracts examples where the model makes mistakes for further analysis.
"""
import argparse
import torch
import json
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NERDataset
from model import BertCRF
from tqdm import tqdm


def extract_entities(tokens, label_ids, idx2labels):
    """Extract entities from BIO tags."""
    entities = []
    current_entity = None

    for i, (token, label_id) in enumerate(zip(tokens, label_ids)):
        label = idx2labels[label_id]

        if label.startswith('B-'):
            if current_entity:
                entities.append(current_entity)
            entity_type = label[2:]
            current_entity = {
                'type': entity_type,
                'start': i,
                'end': i + 1,
                'tokens': [token]
            }
        elif label.startswith('I-'):
            if current_entity and current_entity['type'] == label[2:]:
                current_entity['end'] = i + 1
                current_entity['tokens'].append(token)
            else:
                # Invalid I- tag, treat as new entity (shouldn't happen with CRF constraints)
                if current_entity:
                    entities.append(current_entity)
                current_entity = None
        else:  # O tag
            if current_entity:
                entities.append(current_entity)
                current_entity = None

    if current_entity:
        entities.append(current_entity)

    return entities


def categorize_error(gold_entities, pred_entities):
    """
    Categorize the type of error for this example.

    Returns:
        error_type: str - 'FP', 'FN', 'TYPE', 'BOUNDARY', 'CORRECT'
        details: dict - additional information about the error
    """
    gold_spans = {(e['type'], e['start'], e['end']): e for e in gold_entities}
    pred_spans = {(e['type'], e['start'], e['end']): e for e in pred_entities}

    # Exact match - no error
    if gold_spans == pred_spans:
        return 'CORRECT', {}

    # False positives (predicted but not in gold)
    fps = pred_spans.keys() - gold_spans.keys()
    # False negatives (in gold but not predicted)
    fns = gold_spans.keys() - pred_spans.keys()

    if not fps and not fns:
        return 'CORRECT', {}

    # Check for boundary errors (same type, overlapping spans)
    boundary_errors = []
    for pred_key in fps:
        pred_type, pred_start, pred_end = pred_key
        for gold_key in fns:
            gold_type, gold_start, gold_end = gold_key
            if pred_type == gold_type:
                # Check if spans overlap
                if not (pred_end <= gold_start or pred_start >= gold_end):
                    boundary_errors.append({
                        'gold': gold_key,
                        'pred': pred_key
                    })

    # Check for type errors (same span, different type)
    type_errors = []
    for pred_key in fps:
        pred_type, pred_start, pred_end = pred_key
        for gold_key in fns:
            gold_type, gold_start, gold_end = gold_key
            if pred_start == gold_start and pred_end == gold_end and pred_type != gold_type:
                type_errors.append({
                    'gold': gold_key,
                    'pred': pred_key
                })

    if type_errors:
        return 'TYPE', {'type_errors': type_errors, 'fps': list(fps), 'fns': list(fns)}
    elif boundary_errors:
        return 'BOUNDARY', {'boundary_errors': boundary_errors, 'fps': list(fps), 'fns': list(fns)}
    elif fps and not fns:
        return 'FP', {'fps': list(fps)}
    elif fns and not fps:
        return 'FN', {'fns': list(fns)}
    else:
        return 'MIXED', {'fps': list(fps), 'fns': list(fns)}


def analyze_errors(model, dataloader, device, idx2labels, dataset, output_file):
    """
    Run evaluation and extract error examples.

    Args:
        model: trained model
        dataloader: data loader
        device: torch device
        idx2labels: label index to string mapping
        dataset: dataset object
        output_file: path to save error examples
    """
    model.eval()

    error_examples = {
        'FP': [],      # False positives (hallucinated entities)
        'FN': [],      # False negatives (missed entities)
        'TYPE': [],    # Type errors (wrong entity type)
        'BOUNDARY': [], # Boundary errors (wrong span)
        'MIXED': []    # Mixed errors
    }

    total_examples = 0
    correct_examples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Analyzing errors")):
            # Move to device
            batch_device = {k: v.to(device) for k, v in batch.items()}

            # Get predictions
            _, pred_label_ids = model(
                subword_input_ids=batch_device["subword_input_ids"],
                orig_to_tok_index=batch_device["orig_to_tok_index"],
                attention_mask=batch_device["attention_mask"],
                word_seq_lens=batch_device["word_seq_lens"],
                labels=None
            )

            # Process each item in batch
            batch_size = batch["word_seq_lens"].size(0)

            for i in range(batch_size):
                total_examples += 1

                # Get actual sequence length
                seq_len = batch["word_seq_lens"][i].item()

                # Get original tokens from dataset
                example_idx = batch_idx * dataloader.batch_size + i
                tokens = dataset.data[example_idx]["tokens"][:seq_len]

                # Get gold labels
                gold_label_ids = batch["labels"][i, :seq_len].cpu().tolist()
                gold_labels = [idx2labels[lid] for lid in gold_label_ids]

                # Get predicted labels (reverse the path since CRF returns reversed)
                pred_label_ids_item = pred_label_ids[i, :seq_len].cpu().tolist()
                pred_label_ids_item = list(reversed(pred_label_ids_item))
                pred_labels = [idx2labels[lid] for lid in pred_label_ids_item]

                # Extract entities
                gold_entities = extract_entities(tokens, gold_label_ids, idx2labels)
                pred_entities = extract_entities(tokens, pred_label_ids_item, idx2labels)

                # Categorize error
                error_type, details = categorize_error(gold_entities, pred_entities)

                if error_type == 'CORRECT':
                    correct_examples += 1
                    continue

                # Create error example
                error_example = {
                    'example_idx': example_idx,
                    'tokens': tokens,
                    'gold_labels': gold_labels,
                    'pred_labels': pred_labels,
                    'gold_entities': gold_entities,
                    'pred_entities': pred_entities,
                    'error_details': details
                }

                error_examples[error_type].append(error_example)

    # Print summary
    print("\n" + "="*80)
    print("ERROR ANALYSIS SUMMARY")
    print("="*80)
    print(f"Total examples: {total_examples}")
    print(f"Correct examples: {correct_examples} ({100*correct_examples/total_examples:.2f}%)")
    print(f"Error examples: {total_examples - correct_examples}")
    print()
    print("Error breakdown:")
    for error_type, examples in error_examples.items():
        if examples:
            print(f"  {error_type:12s}: {len(examples):4d} examples")
    print("="*80)

    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            'summary': {
                'total': total_examples,
                'correct': correct_examples,
                'error_counts': {k: len(v) for k, v in error_examples.items()}
            },
            'errors': error_examples
        }, f, indent=2, ensure_ascii=False)

    print(f"\n[Save] Error analysis saved to {output_file}")

    # Print a few examples of each error type
    print("\n" + "="*80)
    print("SAMPLE ERRORS")
    print("="*80)

    for error_type in ['FP', 'FN', 'TYPE', 'BOUNDARY', 'MIXED']:
        examples = error_examples[error_type]
        if not examples:
            continue

        print(f"\n### {error_type} Examples (showing first 3):")
        for ex in examples[:3]:
            print(f"\n  Sentence: {' '.join(ex['tokens'])}")
            print(f"  Gold entities: {ex['gold_entities']}")
            print(f"  Pred entities: {ex['pred_entities']}")
            if ex['error_details']:
                print(f"  Details: {ex['error_details']}")

    return error_examples


def main():
    parser = argparse.ArgumentParser(description="Error analysis for BERT-CRF NER")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data_file", required=True, help="Path to evaluation JSONL file")
    parser.add_argument("--output", default="error_analysis.json", help="Output file for error examples")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--device", default="auto", help="Device: cuda/mps/cpu/auto")

    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    # Load checkpoint
    print(f"\n[Checkpoint] Loading from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    label2idx = checkpoint['label2idx']
    idx2labels = checkpoint['idx2labels']
    model_name = checkpoint.get('model_name', 'bert-base-uncased')

    # Load tokenizer
    print(f"[Tokenizer] Loading {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Load dataset
    print(f"\n[Data] Loading from {args.data_file}")
    dataset = NERDataset(
        file_path=args.data_file,
        tokenizer=tokenizer,
        label2idx=label2idx,
        is_train=False,
        max_length=args.max_length
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=dataset.collate_fn
    )

    # Load model
    print(f"\n[Model] Creating BERT-CRF")
    model = BertCRF(
        bert_model_name=model_name,
        label2idx=label2idx,
        idx2labels=idx2labels,
        add_bio_constraint=True
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    # Run error analysis
    print(f"\n[Analysis] Running error analysis on {len(dataset)} examples...")
    analyze_errors(model, dataloader, device, idx2labels, dataset, args.output)


if __name__ == "__main__":
    main()
