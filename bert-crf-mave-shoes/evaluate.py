"""
Evaluation script for BERT-CRF NER model.
Computes entity-level precision, recall, and F-score.
"""
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NERDataset
from model import BertCRF
from tqdm import tqdm
from collections import defaultdict


def extract_entities(tokens, label_ids, idx2labels):
    """
    Extract entities from label sequence.

    Args:
        tokens: List of words
        label_ids: List of label indices
        idx2labels: Mapping from index to label string

    Returns:
        List of (entity_type, start_idx, end_idx, text) tuples
    """
    entities = []
    current_entity_type = None
    current_start = None
    current_tokens = []

    for i, label_id in enumerate(label_ids):
        label = idx2labels[label_id]

        if label.startswith("B-"):
            # Save previous entity
            if current_entity_type is not None:
                entities.append((
                    current_entity_type,
                    current_start,
                    i,
                    " ".join(current_tokens)
                ))

            # Start new entity
            current_entity_type = label[2:]
            current_start = i
            current_tokens = [tokens[i]]

        elif label.startswith("I-"):
            entity_type = label[2:]

            if current_entity_type == entity_type:
                # Valid continuation
                current_tokens.append(tokens[i])
            else:
                # Invalid continuation - save previous and start new
                if current_entity_type is not None:
                    entities.append((
                        current_entity_type,
                        current_start,
                        i,
                        " ".join(current_tokens)
                    ))
                current_entity_type = entity_type
                current_start = i
                current_tokens = [tokens[i]]

        else:  # O or special tags
            # Save previous entity
            if current_entity_type is not None:
                entities.append((
                    current_entity_type,
                    current_start,
                    i,
                    " ".join(current_tokens)
                ))
                current_entity_type = None
                current_start = None
                current_tokens = []

    # Save last entity
    if current_entity_type is not None:
        entities.append((
            current_entity_type,
            current_start,
            len(tokens),
            " ".join(current_tokens)
        ))

    return entities


def compute_metrics(pred_entities_list, gold_entities_list):
    """
    Compute precision, recall, F-score.

    Args:
        pred_entities_list: List of predicted entity lists
        gold_entities_list: List of gold entity lists

    Returns:
        Dictionary with overall and per-type metrics
    """
    # Overall counts
    total_tp = 0
    total_fp = 0
    total_fn = 0

    # Per-entity-type counts
    entity_types = set()
    for entities in gold_entities_list + pred_entities_list:
        for entity_type, _, _, _ in entities:
            entity_types.add(entity_type)

    per_type_stats = {et: {"tp": 0, "fp": 0, "fn": 0} for et in entity_types}

    # Process each example
    for pred_entities, gold_entities in zip(pred_entities_list, gold_entities_list):
        # Convert to sets for comparison (entity_type, start, end)
        pred_set = set((et, start, end) for et, start, end, _ in pred_entities)
        gold_set = set((et, start, end) for et, start, end, _ in gold_entities)

        # True positives: in both pred and gold
        tp = pred_set & gold_set

        # False positives: in pred but not in gold
        fp = pred_set - gold_set

        # False negatives: in gold but not in pred
        fn = gold_set - pred_set

        # Update overall counts
        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        # Update per-type counts
        for et, _, _ in tp:
            per_type_stats[et]["tp"] += 1
        for et, _, _ in fp:
            per_type_stats[et]["fp"] += 1
        for et, _, _ in fn:
            per_type_stats[et]["fn"] += 1

    # Compute overall metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    overall = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn
    }

    # Compute per-type metrics
    per_type_metrics = {}
    for et in sorted(entity_types):
        tp = per_type_stats[et]["tp"]
        fp = per_type_stats[et]["fp"]
        fn = per_type_stats[et]["fn"]

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

        per_type_metrics[et] = {
            "precision": prec,
            "recall": rec,
            "f1": f,
            "tp": tp,
            "fp": fp,
            "fn": fn
        }

    return overall, per_type_metrics


def evaluate_model(model, dataloader, device, idx2labels, dataset):
    """
    Run evaluation on dataset.

    Returns:
        overall_metrics, per_type_metrics
    """
    model.eval()

    all_pred_entities = []
    all_gold_entities = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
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
                # Get actual sequence length
                seq_len = batch["word_seq_lens"][i].item()

                # Get original tokens from dataset
                example_idx = batch_idx * dataloader.batch_size + i
                tokens = dataset.data[example_idx]["tokens"][:seq_len]

                # Get gold labels
                gold_label_ids = batch["labels"][i, :seq_len].cpu().tolist()

                # Get predicted labels (reverse the path since CRF returns reversed)
                pred_label_ids_item = pred_label_ids[i, :seq_len].cpu().tolist()
                pred_label_ids_item = list(reversed(pred_label_ids_item))

                # Extract entities
                gold_entities = extract_entities(tokens, gold_label_ids, idx2labels)
                pred_entities = extract_entities(tokens, pred_label_ids_item, idx2labels)

                all_gold_entities.append(gold_entities)
                all_pred_entities.append(pred_entities)

    # Compute metrics
    overall, per_type = compute_metrics(all_pred_entities, all_gold_entities)

    return overall, per_type


def main():
    parser = argparse.ArgumentParser(description="Evaluate BERT-CRF NER model")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--data_file", required=True, help="Path to evaluation data (JSONL)")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--max_length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--device", default="auto", help="Device: cuda/mps/cpu/auto")

    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
            print("[Device] Using CUDA GPU")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            print("[Device] Using Apple Silicon GPU (MPS)")
        else:
            device = torch.device("cpu")
            print("[Device] Using CPU")
    else:
        device = torch.device(args.device)
        print(f"[Device] Using device: {args.device}")

    # Load checkpoint
    print(f"\n[Checkpoint] Loading from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    label2idx = checkpoint["label2idx"]
    idx2labels = checkpoint["idx2labels"]
    model_name = checkpoint["model_name"]

    print(f"[Checkpoint] Model: {model_name}")
    entity_labels = [l for l in idx2labels if l not in ['<PAD>', '<START>', '<STOP>']]
    print(f"[Checkpoint] Labels: {entity_labels}")

    # Load tokenizer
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

    # Create model
    print(f"\n[Model] Creating BERT-CRF")
    model = BertCRF(
        bert_model_name=model_name,
        label2idx=label2idx,
        idx2labels=idx2labels,
        add_bio_constraint=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Evaluate
    print(f"\n[Evaluation] Running on {len(dataset)} examples...")
    overall, per_type = evaluate_model(model, dataloader, device, idx2labels, dataset)

    # Print results
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)

    print(f"\nOVERALL:")
    print(f"  Precision: {overall['precision']:.4f}")
    print(f"  Recall:    {overall['recall']:.4f}")
    print(f"  F1-Score:  {overall['f1']:.4f}")
    print(f"  TP: {overall['tp']}  FP: {overall['fp']}  FN: {overall['fn']}")

    if per_type:
        print(f"\nPER ENTITY TYPE:")
        print(f"{'Type':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'TP':<6} {'FP':<6} {'FN':<6}")
        print("-" * 80)

        for entity_type in sorted(per_type.keys()):
            metrics = per_type[entity_type]
            print(f"{entity_type:<15} "
                  f"{metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} "
                  f"{metrics['f1']:<12.4f} "
                  f"{metrics['tp']:<6} "
                  f"{metrics['fp']:<6} "
                  f"{metrics['fn']:<6}")

    print("="*80)
    print(f"\nOverall F1-Score: {overall['f1']:.4f}")


if __name__ == "__main__":
    main()
