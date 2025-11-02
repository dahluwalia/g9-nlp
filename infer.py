# infer.py
import argparse
import json
import torch
from transformers import AutoTokenizer
from models import BertCRF


def stitch_spans(tokens, tags):
    """
    Turn BIO tags into {Attr: value or [values]}.
    Consecutive B-Attr spans of the same Attr become a list.
    """
    attrs = {}
    cur_attr, cur_tokens = None, []

    def flush():
        nonlocal cur_attr, cur_tokens, attrs
        if cur_attr and cur_tokens:
            val = " ".join(cur_tokens)
            if cur_attr in attrs:
                if isinstance(attrs[cur_attr], list):
                    attrs[cur_attr].append(val)
                else:
                    attrs[cur_attr] = [attrs[cur_attr], val]
            else:
                attrs[cur_attr] = val
        cur_attr, cur_tokens = None, []

    for tok, tag in zip(tokens, tags):
        if tag == "O":
            flush()
            continue
        if tag.startswith("B-"):
            flush()
            cur_attr = tag[2:]
            cur_tokens = [tok]
        elif tag.startswith("I-") and cur_attr == tag[2:]:
            cur_tokens.append(tok)
        else:
            # invalid continuation -> flush
            flush()

    flush()
    return attrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/bert_crf.pt")
    ap.add_argument("--query", required=True, help="raw query text")
    ap.add_argument("--max_len", type=int, default=64)
    args = ap.parse_args()

    # Load checkpoint (tags + base model name are stored here)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    tags = ckpt["tags"]
    tag2id = {t: i for i, t in enumerate(tags)}
    id2tag = {i: t for t, i in tag2id.items()}
    base_model = ckpt.get("model_name", "distilbert-base-uncased")

    # Tokenizer & model
    tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    model = BertCRF(base_model, num_tags=len(tags))
    model.load_state_dict(ckpt["model"])
    model.eval()

    # Simple whitespace tokenization to match training format (pre-split words)
    tokens = args.query.split()

    # Tokenize with word alignment info
    enc = tok(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=args.max_len,
    )

    # Build a mask that is True ONLY for the **first subword of each word**.
    # This mirrors training, where only first subwords were labeled.
    word_ids = enc.word_ids()
    first_subword_mask = []
    prev_w = None
    for wi in word_ids:
        if wi is None:
            first_subword_mask.append(False)
        else:
            is_first = wi != prev_w
            first_subword_mask.append(is_first)
        prev_w = wi

    decode_mask = torch.tensor([first_subword_mask], dtype=torch.bool)
    # torchcrf requires the first timestep be True; force it and later drop it.
    decode_mask[:, 0] = True

    # Forward pass to get emissions; we decode with our custom mask
    with torch.no_grad():
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
        )
        # out contains: {"pred_paths": paths, "emissions": emissions, "H": H}
        emissions = out["emissions"]
        paths = model.crf.decode(emissions, mask=decode_mask)

    path = paths[0]  # tag ids at positions where decode_mask==True

    # The first element corresponds to position 0 (forced True); drop it.
    if len(path) > 0:
        path = path[1:]

    # Now map tags 1:1 to words (same count as the number of words, capped).
    # Collect first-subword indices that correspond to real words (skip specials).
    first_word_positions = [
        i for i, wi in enumerate(word_ids)
        if wi is not None and (i == 0 or word_ids[i - 1] != wi)
    ]
    # Remove the first position if it’s the special 0th token we forced
    if first_word_positions and first_word_positions[0] == 0:
        first_word_positions = first_word_positions[1:]

    # Build word-level tags
    word_tags = []
    for _ in range(min(len(tokens), len(path))):
        tid = path.pop(0)
        word_tags.append(id2tag[tid])

    # Stitch spans into attribute dictionary
    attrs = stitch_spans(tokens[:len(word_tags)], word_tags)

    print("TOKENS:", tokens)
    print("TAGS:  ", word_tags)
    print("ATTRS: ", json.dumps(attrs, ensure_ascii=False))


if __name__ == "__main__":
    main()
