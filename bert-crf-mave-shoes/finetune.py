"""
Fine-tune existing BERT-CRF checkpoint on augmented data.

This continues training from a trained checkpoint, using real+synthetic mixed data
to improve performance on rare attributes while preserving strong performance.
"""
import argparse
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from dataset import NERDataset
from model import BertCRF
from tqdm import tqdm
from pathlib import Path


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    steps = 0

    for batch in tqdm(dataloader, desc="Training"):
        batch_device = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        loss = model(
            subword_input_ids=batch_device["subword_input_ids"],
            orig_to_tok_index=batch_device["orig_to_tok_index"],
            attention_mask=batch_device["attention_mask"],
            word_seq_lens=batch_device["word_seq_lens"],
            labels=batch_device["labels"]
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        steps += 1

    return total_loss / steps


def evaluate(model, dataloader, device):
    """Evaluate model."""
    model.eval()
    total_loss = 0
    steps = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch_device = {k: v.to(device) for k, v in batch.items()}

            loss = model(
                subword_input_ids=batch_device["subword_input_ids"],
                orig_to_tok_index=batch_device["orig_to_tok_index"],
                attention_mask=batch_device["attention_mask"],
                word_seq_lens=batch_device["word_seq_lens"],
                labels=batch_device["labels"]
            )

            total_loss += loss.item()
            steps += 1

    return total_loss / steps


def main():
    parser = argparse.ArgumentParser(
        description='Fine-tune BERT-CRF on augmented data'
    )
    # Data
    parser.add_argument('--train_file', required=True,
                       help='Augmented training data (real+synthetic)')
    parser.add_argument('--dev_file', required=True,
                       help='Dev data for validation')

    # Checkpoint
    parser.add_argument('--checkpoint', required=True,
                       help='Trained model checkpoint to continue from')

    # Training
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=3,
                       help='Number of fine-tuning epochs (default: 3)')
    parser.add_argument('--lr', type=float, default=5e-6,
                       help='Learning rate (default: 5e-6, lower than initial training)')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--save_dir', default='ckpt_finetuned',
                       help='Save directory')

    args = parser.parse_args()

    # Create save directory
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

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

    # Load checkpoint
    print(f"\n[Checkpoint] Loading from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    label2idx = checkpoint["label2idx"]
    idx2labels = checkpoint["idx2labels"]
    model_name = checkpoint["model_name"]

    print(f"[Checkpoint] Model: {model_name}")
    print(f"[Checkpoint] Labels: {len(label2idx)}")

    # Load tokenizer
    print(f"\n[Tokenizer] Loading {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Load datasets
    print(f"\n[Data] Loading augmented training data...")
    train_dataset = NERDataset(
        file_path=args.train_file,
        tokenizer=tokenizer,
        label2idx=label2idx,
        is_train=False,  # Don't rebuild vocab
        max_length=args.max_length
    )
    print(f"[Data] Train: {len(train_dataset)} samples")

    print(f"\n[Data] Loading dev data...")
    dev_dataset = NERDataset(
        file_path=args.dev_file,
        tokenizer=tokenizer,
        label2idx=label2idx,
        is_train=False,
        max_length=args.max_length
    )
    print(f"[Data] Dev: {len(dev_dataset)} samples")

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

    # Create model and load weights
    print(f"\n[Model] Creating BERT-CRF")
    model = BertCRF(
        bert_model_name=model_name,
        label2idx=label2idx,
        idx2labels=idx2labels,
        add_bio_constraint=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    print(f"[Model] ✓ Loaded trained weights from checkpoint")

    # Setup optimizer with lower LR
    print(f"\n[Optimizer] Learning rate: {args.lr:.2e}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Fine-tuning loop
    print("\n" + "="*80)
    print("FINE-TUNING FROM CHECKPOINT")
    print("="*80)
    print(f"\nStarting from: {args.checkpoint}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Dev samples: {len(dev_dataset)}\n")

    best_dev_loss = float('inf')

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 80)

        # Train
        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train Loss: {train_loss:.4f}")

        # Evaluate
        dev_loss = evaluate(model, dev_loader, device)
        print(f"Dev Loss: {dev_loss:.4f}")

        # Save if best
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss

            save_path = f"{args.save_dir}/bert_crf.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'label2idx': label2idx,
                'idx2labels': idx2labels,
                'model_name': model_name,
                'epoch': epoch + 1,
                'dev_loss': dev_loss,
            }, save_path)
            print(f"✓ Saved best model to {save_path}")

    print("\n" + "="*80)
    print("FINE-TUNING COMPLETE")
    print("="*80)
    print(f"\nBest model: {args.save_dir}/bert_crf.pt")
    print(f"Best dev loss: {best_dev_loss:.4f}")
    print("\nNext: Evaluate on test set to check improvements on rare attributes")


if __name__ == '__main__':
    main()
