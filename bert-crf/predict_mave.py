#!/usr/bin/env python3
"""
Run BERT-CRF model inference on MAVE data files.
Outputs predictions to a new JSONL file.
"""
import argparse
import json
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NERDataset
from model import BertCRF
from tqdm import tqdm
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Run BERT-CRF inference on MAVE data"
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to model checkpoint (.pt file)"
    )
    parser.add_argument(
        "--data_file",
        required=True,
        help="Path to input JSONL file (e.g., mave_positives_labels_tokens.jsonl)"
    )
    parser.add_argument(
        "--output_file",
        default=None,
        help="Path to output JSONL file (default: <data_file>_predictions.jsonl)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size (default: 32)"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=256,
        help="Max sequence length (default: 256)"
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device: cuda/mps/cpu/auto (default: auto)"
    )
    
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
    model.eval()
    
    # Determine output file
    if args.output_file is None:
        data_path = Path(args.data_file)
        output_file = str(data_path.parent / f"{data_path.stem}_predictions.jsonl")
    else:
        output_file = args.output_file
    
    print(f"\n[Inference] Running on {len(dataset)} examples...")
    print(f"[Output] Predictions will be saved to: {output_file}")
    
    # Run inference and collect predictions
    all_predictions = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Predicting")):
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
                
                # Get original example from dataset
                example_idx = batch_idx * dataloader.batch_size + i
                original_example = dataset.data[example_idx].copy()
                
                # Get predicted labels (reverse the path since CRF returns reversed)
                pred_label_ids_item = pred_label_ids[i, :seq_len].cpu().tolist()
                pred_label_ids_item = list(reversed(pred_label_ids_item))
                predicted_labels = [idx2labels[idx] for idx in pred_label_ids_item]
                
                # Update example with predictions
                original_example["predicted_tags"] = predicted_labels
                # Also add as "predicted_labels" for compatibility
                original_example["predicted_labels"] = predicted_labels
                
                all_predictions.append(original_example)
    
    # Write predictions to output file
    print(f"\n[Output] Writing {len(all_predictions)} predictions to {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for pred in all_predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + '\n')
    
    print(f"[Output] Done! Predictions saved to: {output_file}")
    print(f"[Summary] Processed {len(all_predictions)} examples")


if __name__ == "__main__":
    main()

