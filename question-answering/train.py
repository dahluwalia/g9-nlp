import argparse
import numpy as np
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification
)
from dataset import MAVEDataset

def compute_metrics(eval_pred):
    """
    Compute token-level precision, recall, and F1 for attribute value extraction.

    Ignores special tokens and padding (label = -100)
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Flatten and filter out padding/special tokens (label = -100)
    flat_predictions = []
    flat_labels = []

    for pred_seq, label_seq in zip(predictions, labels):
        for pred, label in zip(pred_seq, label_seq):
            if label != -100: # Skip padding
                flat_predictions.append(pred)
                flat_labels.append(label)
    
    # Convert to numpy arrays
    flat_predictions = np.array(flat_predictions)
    flat_labels = np.array(flat_labels)

    # Calculate metrics for class 1 (evidence tokens)
    true_positives = np.sum((flat_predictions == 1) & (flat_labels == 1))
    false_positives = np.sum((flat_predictions == 1) & (flat_labels == 0))
    false_negatives = np.sum((flat_predictions == 0) & (flat_labels == 1))

    precision = true_positives / (true_positives + false_positives + 1e-10)
    recall = true_positives / (true_positives + false_negatives + 1e-10)
    f1 = 2 * precision * recall / (precision + recall + 1e-10)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": int(true_positives),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
    }



def main():
    parser = argparse.ArgumentParser(description='Train MAVE attribute extraction model')

    # Data arguments
    parser.add_argument('--train_file', type=str, required=True,
                        help='Path to training JSONL file')
    parser.add_argument('--eval_file', type=str, required=True,
                        help='Path to evaluation JSONL file')

    # Model arguments
    parser.add_argument('--model_name', type=str, default='bert-base-uncased',
                        help='Pretrained model name or path')
    parser.add_argument('--max_length', type=int, default=512,
                        help='Maximum sequence length')

    # Training arguments
    parser.add_argument('--output_dir', type=str, default='./output',
                        help='Output directory for model and checkpoints')
    parser.add_argument('--num_train_epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--per_device_train_batch_size', type=int, default=8,
                        help='Training batch size per device')
    parser.add_argument('--per_device_eval_batch_size', type=int, default=16,
                        help='Evaluation batch size per device')
    parser.add_argument('--learning_rate', type=float, default=5e-5,
                        help='Learning rate')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup ratio')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--logging_steps', type=int, default=100,
                        help='Log every N steps')
    parser.add_argument('--eval_steps', type=int, default=500,
                        help='Evaluate every N steps')
    parser.add_argument('--save_steps', type=int, default=500,
                        help='Save checkpoint every N steps')
    parser.add_argument('--save_total_limit', type=int, default=2,
                        help='Maximum number of checkpoints to keep')
    parser.add_argument('--resume_from_checkpoint', type=str, default=None,
                        help='Path to specific checkpoint to resume from (default: auto-detect latest)')
    parser.add_argument('--no_resume', action='store_true',
                        help='Force training from scratch, ignore existing checkpoints')

    args = parser.parse_args()

    # Initialize tokenizer
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    # Load datasets
    print(f"Loading training data from: {args.train_file}")
    train_dataset = MAVEDataset(
        jsonl_path=args.train_file,
        tokenizer=tokenizer,
        max_length=args.max_length
    )
    print(f"Training examples: {len(train_dataset)}")

    print(f"Loading evaluation data from: {args.eval_file}")
    eval_dataset = MAVEDataset(
        jsonl_path=args.eval_file,
        tokenizer=tokenizer,
        max_length=args.max_length
    )
    print(f"Evaluation examples: {len(eval_dataset)}")

    # Initialize model for token classification (2 classes: 0=background, 1=evidence)
    print(f"Loading model: {args.model_name}")
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=2,
        id2label={0: "O", 1: "EVIDENCE"},
        label2id={"O": 0, "EVIDENCE": 1}
    )

    # Data collator (handles dynamic padding within batches)
    # Note: truncation already handled in Dataset class
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_dir=f"{args.output_dir}/logs",
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        fp16=True,
    )

    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        tokenizer=tokenizer
    )

    # Check for existing checkpoints to resume from
    checkpoint = None
    if args.no_resume:
        print("\n--no_resume flag set, starting from scratch\n")
    elif args.resume_from_checkpoint:
        # User specified a checkpoint explicitly
        checkpoint = args.resume_from_checkpoint
        print(f"\nResuming from specified checkpoint: {checkpoint}\n")
    else:
        # Auto-detect latest checkpoint
        output_path = Path(args.output_dir)
        if output_path.exists():
            checkpoints = list(output_path.glob("checkpoint-*"))
            if checkpoints:
                # Sort by step number and get the latest
                latest_checkpoint = max(checkpoints, key=lambda p: int(p.name.split("-")[1]))
                checkpoint = str(latest_checkpoint)
                print(f"\nFound existing checkpoint: {checkpoint}")
                print("  Resuming training from this checkpoint...\n")

    # Train
    print("\n" + "="*50)
    if checkpoint:
        print("Resuming training...")
    else:
        print("Starting training from scratch...")
    print("="*50 + "\n")

    trainer.train(resume_from_checkpoint=checkpoint)

    # Evaluate
    print("\n" + "="*50)
    print("Evaluating on eval set...")
    print("="*50 + "\n")

    eval_results = trainer.evaluate()
    print("\nEvaluation Results:")
    for key, value in eval_results.items():
        print(f"  {key}: {value}")

    # Save final model
    print(f"\nSaving model to: {args.output_dir}")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("\nTraining completed successfully!")


if __name__ == '__main__':
    main()
