"""
Training script for BERT-CRF NER model.
Fixed version using word-level CRF.
"""
import argparse
import torch
import os
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NERDataset
from model import BertCRF
from tqdm import tqdm


def train_epoch(model, dataloader, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_tokens = 0

    with tqdm(dataloader, desc=f"Epoch {epoch} [train]") as pbar:
        for batch in pbar:
            # Move to device
            batch = {k: v.to(device) for k, v in batch.items()}

            # Forward pass
            loss = model(
                subword_input_ids=batch["subword_input_ids"],
                orig_to_tok_index=batch["orig_to_tok_index"],
                attention_mask=batch["attention_mask"],
                word_seq_lens=batch["word_seq_lens"],
                labels=batch["labels"]
            )

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Accumulate loss
            total_loss += loss.item()
            total_tokens += batch["word_seq_lens"].sum().item()

            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    avg_loss_per_token = total_loss / total_tokens

    return avg_loss, avg_loss_per_token


def evaluate(model, dataloader, device, epoch):
    """Evaluate on dev/test set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        with tqdm(dataloader, desc=f"Epoch {epoch} [eval]") as pbar:
            for batch in pbar:
                batch = {k: v.to(device) for k, v in batch.items()}

                loss = model(
                    subword_input_ids=batch["subword_input_ids"],
                    orig_to_tok_index=batch["orig_to_tok_index"],
                    attention_mask=batch["attention_mask"],
                    word_seq_lens=batch["word_seq_lens"],
                    labels=batch["labels"]
                )

                total_loss += loss.item()
                total_tokens += batch["word_seq_lens"].sum().item()

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    avg_loss_per_token = total_loss / total_tokens

    return avg_loss, avg_loss_per_token


def main():
    parser = argparse.ArgumentParser(description="Train BERT-CRF for NER")
    parser.add_argument("--train_file", required=True, help="Path to training JSONL file")
    parser.add_argument("--dev_file", required=True, help="Path to dev JSONL file")
    parser.add_argument("--model_name", default="bert-base-uncased", help="BERT model name")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=128, help="Max sequence length")
    parser.add_argument("--save_dir", default="ckpt", help="Directory to save model")
    parser.add_argument("--device", default="auto", help="Device: cuda/mps/cpu/auto")
    parser.add_argument("--no_bio_constraint", action="store_true", help="Disable BIO constraints in CRF")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="Gradient accumulation steps (effective batch size = batch_size * grad_accum_steps)")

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
        print(f"[Device] Using specified device: {args.device}")

    # Load tokenizer
    print(f"\n[Tokenizer] Loading {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    # Build label vocabulary from both train and dev datasets
    # This ensures all labels are included, even if they only appear in dev
    print(f"\n[Data] Building label vocabulary from train and dev data...")
    import json
    from dataset import build_label_idx
    
    # Load both datasets to collect all labels
    all_data = []
    print(f"  Loading {args.train_file}...")
    with open(args.train_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))
    
    print(f"  Loading {args.dev_file}...")
    with open(args.dev_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))
    
    # Build label vocabulary from combined data
    idx2labels, label2idx = build_label_idx(all_data)
    
    # Load datasets with the pre-built label mapping
    print(f"\n[Data] Loading training data...")
    train_dataset = NERDataset(
        file_path=args.train_file,
        tokenizer=tokenizer,
        label2idx=label2idx,
        is_train=False,  # Don't rebuild labels, use provided mapping
        max_length=args.max_length
    )

    print(f"\n[Data] Loading dev data...")
    dev_dataset = NERDataset(
        file_path=args.dev_file,
        tokenizer=tokenizer,
        label2idx=label2idx,  # Use same label mapping
        is_train=False,
        max_length=args.max_length
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=dev_dataset.collate_fn
    )

    # Create model
    print(f"\n[Model] Creating BERT-CRF model...")
    model = BertCRF(
        bert_model_name=args.model_name,
        label2idx=label2idx,
        idx2labels=idx2labels,
        add_bio_constraint=not args.no_bio_constraint
    )
    model = model.to(device)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training loop
    print(f"\n[Training] Starting training for {args.epochs} epochs...")
    print(f"  Train size: {len(train_dataset)}")
    print(f"  Dev size: {len(dev_dataset)}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Label vocab size: {len(label2idx)}")
    print(f"  Labels: {idx2labels}\n")

    best_dev_loss = float('inf')
    best_model_state = None

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss, train_loss_per_token = train_epoch(model, train_loader, optimizer, device, epoch, args.grad_accum_steps)

        # Evaluate
        dev_loss, dev_loss_per_token = evaluate(model, dev_loader, device, epoch)

        # Print epoch summary
        print(f"\nEpoch {epoch}/{args.epochs}:")
        print(f"  Train Loss: {train_loss:.4f} (per batch) | {train_loss_per_token:.4f} (per token)")
        print(f"  Dev Loss:   {dev_loss:.4f} (per batch) | {dev_loss_per_token:.4f} (per token)")

        # Save best model
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_model_state = {
                'model_state_dict': model.state_dict(),
                'label2idx': label2idx,
                'idx2labels': idx2labels,
                'model_name': args.model_name,
                'epoch': epoch,
                'dev_loss': dev_loss
            }
            print(f"  [*] New best dev loss: {best_dev_loss:.4f}")

    # Save best model
    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, "bert_crf.pt")

    if best_model_state:
        torch.save(best_model_state, save_path)
        print(f"\n[Save] Best model saved to {save_path}")
        print(f"       Best dev loss: {best_dev_loss:.4f}")
    else:
        print(f"\n[Warning] No model saved (training may have failed)")


if __name__ == "__main__":
    main()
