# data.py
import json
from typing import List, Tuple, Set
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

class TagSchema:
    def __init__(self, attributes: List[str], scheme: str = "BIO"):
        assert scheme in {"BIO", "BILOU"}
        self.scheme = scheme
        self.tags = ["O"]
        for a in attributes:
            if scheme == "BIO":
                self.tags += [f"B-{a}", f"I-{a}"]
            else:
                self.tags += [f"B-{a}", f"I-{a}", f"L-{a}", f"U-{a}"]
        self.tag2id = {t: i for i, t in enumerate(self.tags)}
        self.id2tag = {i: t for t, i in self.tag2id.items()}

    def illegal_transitions(self) -> Set[Tuple[int, int]]:
        """Illegal transitions for BIO, used to hard-mask CRF transitions."""
        ill = set()
        if self.scheme != "BIO":
            return ill
        for i, ti in enumerate(self.tags):
            for j, tj in enumerate(self.tags):
                if tj.startswith("I-"):
                    attr_to = tj[2:]
                    bad = (
                        ti == "O" or
                        (ti.startswith("B-") and ti[2:] != attr_to) or
                        (ti.startswith("I-") and ti[2:] != attr_to)
                    )
                    if bad:
                        ill.add((i, j))
        return ill

class NERDataset(Dataset):
    """
    Expects JSONL lines with:
      {"tokens": [...], "labels": [...]}
    Uses is_split_into_words=True so we align BIO to first subword;
    subsequent subwords get label -100 (ignored in loss).
    """
    def __init__(
        self,
        path: str,
        tokenizer: PreTrainedTokenizerBase,
        tag_schema: TagSchema,
        max_len: int = 64
    ):
        self.recs = [json.loads(l) for l in open(path, "r", encoding="utf-8")]
        self.tok = tokenizer
        self.schema = tag_schema
        self.max_len = max_len

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, idx):
        r = self.recs[idx]
        tokens = r["tokens"]
        labels = r["labels"]
        assert len(tokens) == len(labels), "tokens/labels length mismatch"

        enc = self.tok(
            tokens,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        # word_ids() available via fast tokenizers
        word_ids = enc.word_ids()
        label_ids = []
        prev_word = None
        for wi in word_ids:
            if wi is None:
                label_ids.append(-100)  # [CLS]/[SEP]/[PAD]
            elif wi != prev_word:
                # first subword of this word
                label_ids.append(self.schema.tag2id[labels[wi]])
            else:
                # subsequent subword pieces -> ignore in loss
                label_ids.append(-100)
            prev_word = wi

        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(label_ids, dtype=torch.long)
        return item
