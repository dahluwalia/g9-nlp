# train_ner.py
import argparse
import json
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from data import TagSchema, NERDataset
from models import BertCRF


def read_schema(path: str):
    with open(path, "r", encoding="utf-8") as f:
        sc = json.load(f)
    return sc["attributes"], sc.get("tagging", "BIO")


def collate(batch):
    keys = batch[0].keys()
    out = {}
    for k in keys:
        out[k] = torch.stack([b[k] for b in batch])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="schema.json")
    ap.add_argument("--train", default="train.jsonl")
    ap.add_argument("--dev", default="dev.jsonl")
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=64)
    ap.add_argument("--save_dir", default="ckpt")
    args = ap.parse_args()

    # Tokenizer & schema
    attributes, scheme = read_schema(args.schema)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    schema = TagSchema(attributes, scheme)

    # Datasets
    train_ds = NERDataset(args.train, tokenizer, schema, max_len=args.max_len)
    dev_ds = NERDataset(args.dev, tokenizer, schema, max_len=args.max_len)

    # Model
    model = BertCRF(
        model_name=args.model_name,
        num_tags=len(schema.tags),
        illegal_transitions=schema.illegal_transitions()
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Dataloaders
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate
    )
    dev_loader = DataLoader(
        dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
    )

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    os.makedirs(args.save_dir, exist_ok=True)
    best_dev = float("inf")

    for ep in range(1, args.epochs + 1):
        # ----- Train -----
        model.train()
        tr_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {ep} train"):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = out["loss"]

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            tr_loss += loss.item()

        tr_loss /= max(1, len(train_loader))

        # ----- Dev -----
        model.eval()
        dv_loss = 0.0
        with torch.no_grad():
            for batch in tqdm(dev_loader, desc=f"Epoch {ep} dev"):
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                dv_loss += out["loss"].item()

        dv_loss /= max(1, len(dev_loader))
        print(f"Epoch {ep}: train_loss={tr_loss:.4f}  dev_loss={dv_loss:.4f}")

        # ----- Save best -----
        if dv_loss < best_dev:
            best_dev = dv_loss
            ckpt_path = os.path.join(args.save_dir, "bert_crf.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "tags": schema.tags,              # needed for inference
                    "model_name": args.model_name,    # to reload same encoder
                },
                ckpt_path,
            )
            print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
