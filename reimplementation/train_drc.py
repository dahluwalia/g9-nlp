# train_drc.py
import argparse, json, os, torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from drc import DRC
from tqdm import tqdm

class PairDS(Dataset):
    def __init__(self, path):
        self.recs = [json.loads(l) for l in open(path, "r", encoding="utf-8")]
    def __len__(self): return len(self.recs)
    def __getitem__(self, i): return self.recs[i]

def mean_pool(last_hidden, attn_mask):
    mask = attn_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)

def encode(texts, tok, enc, max_len=24, device="cpu"):
    batch = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len)
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        out = enc(**batch)
    return mean_pool(out.last_hidden_state, batch["attention_mask"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save", default="ckpt/drc.pt")
    args = ap.parse_args()

    os.makedirs("ckpt", exist_ok=True)
    ds = PairDS(args.pairs)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    tok = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    enc = AutoModel.from_pretrained(args.model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc.to(device)
    drc = DRC(hidden_size=enc.config.hidden_size).to(device)

    # Optionally fine-tune encoder jointly; start frozen for stability
    for p in enc.parameters(): p.requires_grad = False

    opt = torch.optim.AdamW(drc.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for ep in range(1, args.epochs+1):
        drc.train()
        tot = 0.0
        for batch in tqdm(dl, desc=f"Epoch {ep}"):
            attrs = [b["attr_text"] for b in batch]
            prods = [b["product_text"] for b in batch]
            y = torch.tensor([b["label"] for b in batch], dtype=torch.float32, device=device)

            attr_vec = encode(attrs, tok, enc, device=device)
            prod_vec = encode(prods, tok, enc, device=device)

            logits = drc(attr_vec, prod_vec)
            loss = loss_fn(logits, y)

            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()

        print(f"Epoch {ep}  loss={tot/len(dl):.4f}")

    torch.save({
        "drc": drc.state_dict(),
        "encoder": enc.state_dict(),        # encoder kept frozen; saved for versioning
        "model_name": args.model_name
    }, args.save)
    print("Saved", args.save)

if __name__ == "__main__":
    main()
