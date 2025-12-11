import argparse
import json
import re
import string
import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForTokenClassification
from dataset import MAVEDataset
from torch.utils.data import DataLoader
from tqdm import tqdm


def normalize_text_squad(text):

    def remove_articles(text):
        regex = re.compile(r'\b(a|an|the)\b', re.UNICODE)
        return re.sub(regex, ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def extract_top_prediction(tokens, span_mask, scores):
    """Extract the top prediction span from model outputs.

    Args:
        tokens: List of tokens
        span_mask: Boolean mask indicating predicted tokens
        scores: Confidence scores per token

    Returns:
        top_prediction: String of top predicted span (empty if no prediction)
        top_score: Confidence score of top prediction
    """
    pred_evidences = []

    # Find contiguous spans
    in_span = False
    current_span_start = None

    for i, (is_evidence, token, score) in enumerate(zip(span_mask, tokens, scores)):
        if is_evidence and not in_span:
            # Start new span
            in_span = True
            current_span_start = i
        elif not is_evidence and in_span:
            # End current span
            span_tokens = tokens[current_span_start:i]
            span_scores = scores[current_span_start:i]
            span_text = ' '.join([t.decode('utf-8') if isinstance(t, bytes) else t
                                  for t in span_tokens])
            span_text = span_text.replace(' ##', '')  # Handle BERT wordpieces
            max_score = max(span_scores)
            pred_evidences.append((max_score, span_text))
            in_span = False

    # Handle span at end
    if in_span:
        span_tokens = tokens[current_span_start:]
        span_scores = scores[current_span_start:]
        span_text = ' '.join([t.decode('utf-8') if isinstance(t, bytes) else t
                              for t in span_tokens])
        span_text = span_text.replace(' ##', '')
        max_score = max(span_scores)
        pred_evidences.append((max_score, span_text))

    # Return top prediction by score
    if pred_evidences:
        top_score, top_prediction = sorted(pred_evidences, reverse=True)[0]
        return top_prediction, top_score
    else:
        return '', 0.0


def get_measure_str(true_evidences, top_prediction):
    """Returns classification of prediction (same as MAVE paper).

    Returns one of:
        'n_n': NN - Correctly predicted "No value"
        'n_a': NV - False positive (predicted value when none exists)
        'a_n': VN - False negative (missed existing value)
        'a_a': VC - Correct value extracted
        'a_b': VW - Wrong value extracted
    """
    # Normalize ground truth values
    normalized_true_evidences = set()
    for evidence in true_evidences:
        normalized_evidence = normalize_text_squad(evidence['value'])
        if normalized_evidence:
            normalized_true_evidences.add(normalized_evidence)

    # Normalize prediction
    normalized_top_prediction = normalize_text_squad(top_prediction)

    # Five cases
    if not normalized_true_evidences and not normalized_top_prediction:
        return 'n_n'  # NN: Correctly predicted "No value"
    elif not normalized_true_evidences:
        return 'n_a'  # NV: False positive
    elif not normalized_top_prediction:
        return 'a_n'  # VN: False negative
    elif normalized_top_prediction in normalized_true_evidences:
        return 'a_a'  # VC: Correct value
    else:
        return 'a_b'  # VW: Wrong value


def compute_value_level_metrics(counts):
    """Compute P/R/F1 from counts (same as MAVE paper).

    Args:
        counts: Dict with keys 'n_n', 'n_a', 'a_n', 'a_a', 'a_b'

    Returns:
        Dict with precision, recall, f1
    """
    vc = counts['a_a']  # Correct values
    vw = counts['a_b']  # Wrong values
    vn = counts['a_n']  # Missed values
    nv = counts['n_a']  # False positives
    nn = counts['n_n']  # Correct negatives

    # Precision = VC / (VC + VW + NV)
    precision = vc / (vc + vw + nv) if (vc + vw + nv) > 0 else 0.0

    # Recall = VC / (VC + VW + VN)
    recall = vc / (vc + vw + vn) if (vc + vw + vn) > 0 else 0.0

    # F1
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'vc': vc,
        'vw': vw,
        'vn': vn,
        'nv': nv,
        'nn': nn
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model')
    parser.add_argument('--test_file', type=str, required=True,
                        help='Path to test JSONL file')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Confidence threshold for predictions')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Max sequence length')

    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'


    print("="*80)
    print(f"Model: {args.model_path}")
    print(f"Test file: {args.test_file}")
    print(f"Threshold: {args.threshold}")
    print(f"Device: {device}")
    print()

    # Load model and tokenizer
    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForTokenClassification.from_pretrained(args.model_path)
    model.to(device)
    model.eval()

    # Load test data
    print("Loading test data...")
    test_dataset = MAVEDataset(
        jsonl_path=args.test_file,
        tokenizer=tokenizer,
        max_length=args.max_length
    )

    dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Load raw examples for ground truth
    examples = []
    with open(args.test_file, 'r') as f:
        for line in f:
            examples.append(json.loads(line))

    # Run inference
    print("\nRunning inference...")

    # Overall counts
    overall_counts = {
        'n_n': 0,
        'n_a': 0,
        'a_n': 0,
        'a_a': 0,
        'a_b': 0
    }

    # Per-category counts
    category_counts = {}

    # Per-attribute counts
    attribute_counts = {}

    example_idx = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move to device
            batch_device = {k: v.to(device) for k, v in batch.items()}

            # Get predictions
            outputs = model(
                input_ids=batch_device['input_ids'],
                attention_mask=batch_device['attention_mask'],
                token_type_ids=batch_device.get('token_type_ids', None)
            )

            logits = outputs.logits  # [batch_size, seq_len, 2]
            probs = torch.softmax(logits, dim=-1)
            confidences = probs[:, :, 1]  # Confidence for class 1
            predictions = (confidences >= args.threshold).cpu().numpy()
            confidences = confidences.cpu().numpy()
            attention_mask = batch['attention_mask'].cpu().numpy()

            # Process each example in batch
            for i in range(len(predictions)):
                example = examples[example_idx]
                example_idx += 1

                # Get mask for valid tokens (not padding, not special tokens)
                mask = attention_mask[i].astype(bool)

                # Get tokens - need to decode from model
                # For simplicity, we'll use the tokenizer to get tokens
                input_ids = batch['input_ids'][i].cpu().tolist()
                tokens = tokenizer.convert_ids_to_tokens(input_ids)

                # Apply mask
                valid_predictions = predictions[i][mask]
                valid_confidences = confidences[i][mask]
                valid_tokens = [t for t, m in zip(tokens, mask) if m]

                # Extract top prediction
                top_prediction, top_score = extract_top_prediction(
                    valid_tokens, valid_predictions, valid_confidences
                )

                # Get ground truth
                true_evidences = example['attributes'][0].get('evidences', [])
                category = example['category']
                attribute = example['attributes'][0]['key']

                # Classify
                measure_str = get_measure_str(true_evidences, top_prediction)

                # Update overall counts
                overall_counts[measure_str] += 1

                # Update category counts
                if category not in category_counts:
                    category_counts[category] = {
                        'n_n': 0, 'n_a': 0, 'a_n': 0, 'a_a': 0, 'a_b': 0
                    }
                category_counts[category][measure_str] += 1

                # Update attribute counts
                if attribute not in attribute_counts:
                    attribute_counts[attribute] = {
                        'n_n': 0, 'n_a': 0, 'a_n': 0, 'a_a': 0, 'a_b': 0
                    }
                attribute_counts[attribute][measure_str] += 1

    # Compute overall metrics
    print("\n" + "="*80)
    print("OVERALL RESULTS")
    print("="*80)

    overall_metrics = compute_value_level_metrics(overall_counts)

    print(f"\nOverall Metrics:")
    print(f"  Precision: {overall_metrics['precision']:.4f}")
    print(f"  Recall:    {overall_metrics['recall']:.4f}")
    print(f"  F1 Score:  {overall_metrics['f1']:.4f}")

    print(f"\nOverall Counts:")
    print(f"  VC (Correct values):     {overall_metrics['vc']:>6d}")
    print(f"  VW (Wrong values):       {overall_metrics['vw']:>6d}")
    print(f"  VN (Missed values):      {overall_metrics['vn']:>6d}")
    print(f"  NV (False positives):    {overall_metrics['nv']:>6d}")
    print(f"  NN (Correct negatives):  {overall_metrics['nn']:>6d}")
    print(f"  Total:                   {sum(overall_counts.values()):>6d}")

    # Compute per-category metrics
    print("\n" + "="*80)
    print("PER-CATEGORY RESULTS")
    print("="*80)

    # Sort categories by name
    sorted_categories = sorted(category_counts.keys())

    for category in sorted_categories:
        counts = category_counts[category]
        metrics = compute_value_level_metrics(counts)
        total = sum(counts.values())

        print(f"\n{category}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  Examples:  {total}")

    # Compute per-attribute metrics
    print("\n" + "="*80)
    print("PER-ATTRIBUTE RESULTS")
    print("="*80)

    # Sort attributes by name
    sorted_attributes = sorted(attribute_counts.keys())

    for attribute in sorted_attributes:
        counts = attribute_counts[attribute]
        metrics = compute_value_level_metrics(counts)
        total = sum(counts.values())

        print(f"\n{attribute}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1 Score:  {metrics['f1']:.4f}")
        print(f"  Examples:  {total}")



if __name__ == '__main__':
    main()
