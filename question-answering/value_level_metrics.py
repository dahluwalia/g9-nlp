import re
import string
import json
import numpy as np
from transformers import TrainerCallback


def normalize_text_squad(text):
    """Text normalization from SQuAD 2.0 eval script (same as MAVE paper)."""
    if not text:
        return ""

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


def extract_top_prediction_from_logits(logits, attention_mask, tokenizer, threshold=0.5):
    """Extract top prediction from model logits.

    Args:
        logits: [seq_len, 2] logits
        attention_mask: [seq_len] mask
        tokenizer: Tokenizer to decode
        threshold: Confidence threshold

    Returns:
        top_prediction: String of top predicted span
    """
    # Get probabilities and predictions
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)  # Softmax
    confidences = probs[:, 1]  # Confidence for class 1
    predictions = confidences >= threshold

    # Only look at valid (non-padding) tokens
    valid_mask = attention_mask.astype(bool)

    # Find contiguous spans
    pred_spans = []
    in_span = False
    span_start = None

    for i, (is_valid, is_pred, conf) in enumerate(zip(valid_mask, predictions, confidences)):
        if not is_valid:
            continue

        if is_pred and not in_span:
            # Start new span
            in_span = True
            span_start = i
        elif not is_pred and in_span:
            # End span
            span_end = i
            span_conf = confidences[span_start:span_end].max()
            pred_spans.append((span_start, span_end, span_conf))
            in_span = False

    # Handle span at end
    if in_span:
        span_end = len(predictions)
        span_conf = confidences[span_start:span_end].max()
        pred_spans.append((span_start, span_end, span_conf))

    # Get text for each span and return top by confidence
    if pred_spans:
        top_span = max(pred_spans, key=lambda x: x[2])
        span_start, span_end, _ = top_span

        # Get input IDs and decode
        # Note: This is a simplified version - in practice you'd need to pass input_ids
        return ""  # Placeholder - need input_ids to decode properly
    else:
        return ""


def compute_value_level_metrics_batch(logits, labels, examples, tokenizer, threshold=0.5):
    """Compute value-level metrics for a batch.

    Args:
        logits: [batch_size, seq_len, 2]
        labels: [batch_size, seq_len]
        examples: List of raw JSON examples
        tokenizer: Tokenizer
        threshold: Confidence threshold

    Returns:
        Dict with counts (n_n, n_a, a_n, a_a, a_b)
    """
    counts = {'n_n': 0, 'n_a': 0, 'a_n': 0, 'a_a': 0, 'a_b': 0}

    batch_size = logits.shape[0]

    for i in range(batch_size):
        example = examples[i]
        example_logits = logits[i]
        example_labels = labels[i]

        # Get attention mask (non-padding positions)
        attention_mask = (example_labels != -100).astype(float)

        # Extract top prediction
        # This is simplified - in practice we need input_ids
        # For now, we'll use the logits to identify predicted spans
        probs = np.exp(example_logits) / np.exp(example_logits).sum(axis=-1, keepdims=True)
        confidences = probs[:, 1]
        predictions = (confidences >= threshold) & attention_mask.astype(bool)

        # Check if any prediction
        has_prediction = predictions.sum() > 0

        # Get ground truth
        true_evidences = example['attributes'][0].get('evidences', [])
        has_truth = len(true_evidences) > 0

        # Classify (simplified - without actual text matching)
        if not has_truth and not has_prediction:
            counts['n_n'] += 1
        elif not has_truth and has_prediction:
            counts['n_a'] += 1
        elif has_truth and not has_prediction:
            counts['a_n'] += 1
        else:
            # Would need to check text match - for now assume correct
            # This is a limitation without full decoding
            counts['a_a'] += 1

    return counts


def compute_metrics_from_counts(counts):
    """Compute P/R/F1 from counts."""
    vc = counts['a_a']
    vw = counts['a_b']
    vn = counts['a_n']
    nv = counts['n_a']

    precision = vc / (vc + vw + nv) if (vc + vw + nv) > 0 else 0.0
    recall = vc / (vc + vw + vn) if (vc + vw + vn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'value_precision': precision,
        'value_recall': recall,
        'value_f1': f1
    }


class ValueLevelMetricsCallback(TrainerCallback):
    """Callback to compute value-level metrics during training.

    Note: This is a simplified version. For accurate value-level metrics,
    you should use evaluate_value_level.py after training, which has full
    access to input_ids for proper text decoding.
    """

    def __init__(self, eval_dataset, tokenizer):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.examples = []

        # Load raw examples
        with open(eval_dataset.jsonl_path, 'r') as f:
            for line in f:
                self.examples.append(json.loads(line))

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Called after evaluation."""
        # Note: We don't have direct access to predictions here
        # This would require custom evaluation loop
        pass


# Alternative: Custom compute_metrics that approximates value-level
def compute_value_level_metrics_approximate(eval_pred):
    """
    Approximate value-level metrics from token predictions.

    This is a compromise - gives rough estimate but not exact.
    For exact metrics, use evaluate_value_level.py separately.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Token-level metrics (fast, for training monitoring)
    flat_predictions = []
    flat_labels = []

    for pred_seq, label_seq in zip(predictions, labels):
        for pred, label in zip(pred_seq, label_seq):
            if label != -100:
                flat_predictions.append(pred)
                flat_labels.append(label)

    flat_predictions = np.array(flat_predictions)
    flat_labels = np.array(flat_labels)

    tp = np.sum((flat_predictions == 1) & (flat_labels == 1))
    fp = np.sum((flat_predictions == 1) & (flat_labels == 0))
    fn = np.sum((flat_predictions == 0) & (flat_labels == 1))

    token_precision = tp / (tp + fp + 1e-10)
    token_recall = tp / (tp + fn + 1e-10)
    token_f1 = 2 * token_precision * token_recall / (token_precision + token_recall + 1e-10)

    # Approximate value-level metrics
    # Count examples with any positive prediction
    batch_size = predictions.shape[0]

    example_predictions = []
    example_labels = []

    for i in range(batch_size):
        # Has prediction if any token is predicted as class 1
        has_pred = np.any(predictions[i][labels[i] != -100] == 1)
        # Has label if any token is labeled as class 1
        has_label = np.any(labels[i][labels[i] != -100] == 1)

        example_predictions.append(has_pred)
        example_labels.append(has_label)

    example_predictions = np.array(example_predictions)
    example_labels = np.array(example_labels)

    # Approximate counts (without text matching)
    vc_approx = np.sum(example_predictions & example_labels)  # Both predict and label
    vn = np.sum(~example_predictions & example_labels)  # Label but no prediction
    nv = np.sum(example_predictions & ~example_labels)  # Prediction but no label
    nn = np.sum(~example_predictions & ~example_labels)  # Neither

    # Assume all co-occurrences are correct (overestimate)
    value_precision = vc_approx / (vc_approx + nv) if (vc_approx + nv) > 0 else 0.0
    value_recall = vc_approx / (vc_approx + vn) if (vc_approx + vn) > 0 else 0.0
    value_f1 = 2 * value_precision * value_recall / (value_precision + value_recall) if (value_precision + value_recall) > 0 else 0.0

    return {
        # Token-level (exact)
        'token_precision': float(token_precision),
        'token_recall': float(token_recall),
        'token_f1': float(token_f1),
        # Value-level (approximate - upper bound)
        'value_precision_approx': float(value_precision),
        'value_recall_approx': float(value_recall),
        'value_f1_approx': float(value_f1),
        # Counts
        'true_positives': int(tp),
        'false_positives': int(fp),
        'false_negatives': int(fn),
    }
