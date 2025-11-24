"""
Dataset loader for JSONL format NER data.
Adapted from pytorch_neural_crf to work with JSONL files.
"""
import json
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerFast
from typing import List, Dict
from crf import START_TAG, STOP_TAG, PAD


def build_label_idx(data: List[Dict], tagging_scheme: str = "BIO") -> tuple:
    """
    Build label to index mapping from data.

    Args:
        data: List of {"tokens": [...], "labels": [...]} or {"tokens": [...], "tags": [...]}
        tagging_scheme: "BIO" or "BIOES"

    Returns:
        (idx2labels, label2idx)
    """
    label_set = set()

    for item in data:
        # Support both "labels" and "tags" keys
        labels = item.get("labels") or item.get("tags", [])
        for label in labels:
            label_set.add(label)

    # Sort labels for consistency
    labels = sorted(list(label_set))

    # Add special tags
    idx2labels = [PAD, START_TAG, STOP_TAG] + labels
    label2idx = {label: idx for idx, label in enumerate(idx2labels)}

    print(f"[Data Info] Found {len(labels)} labels: {labels}")
    print(f"[Data Info] Total label vocab size (with special tags): {len(idx2labels)}")

    return idx2labels, label2idx


class NERDataset(Dataset):
    """
    Dataset for NER from JSONL files.

    Each line in JSONL: {"tokens": ["word1", "word2", ...], "labels": ["O", "B-PER", ...]}
    """

    def __init__(self, file_path: str, tokenizer: PreTrainedTokenizerFast,
                 label2idx: Dict[str, int] = None, is_train: bool = False,
                 max_length: int = None):
        """
        Args:
            file_path: Path to JSONL file
            tokenizer: HuggingFace tokenizer
            label2idx: Label to index mapping (build from training data if None and is_train=True)
            is_train: Whether this is training data
            max_length: Maximum sequence length (None = no limit)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load data
        print(f"[Data Info] Loading data from {file_path}")
        self.data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))

        print(f"[Data Info] Loaded {len(self.data)} examples")

        # Build or use label mapping
        if is_train and label2idx is None:
            print("[Data Info] Building label vocabulary from training data")
            self.idx2labels, self.label2idx = build_label_idx(self.data)
        elif label2idx is not None:
            self.label2idx = label2idx
            self.idx2labels = [None] * len(label2idx)
            for label, idx in label2idx.items():
                self.idx2labels[idx] = label
        else:
            raise ValueError("label2idx must be provided for non-training data")

        # Process all examples
        self.features = self._process_data()

    def _process_data(self) -> List[Dict]:
        """
        Convert raw data to features with BERT tokenization.

        Returns list of feature dicts with:
        - input_ids: BERT subword token IDs
        - attention_mask: attention mask for BERT
        - orig_to_tok_index: mapping from word index to first subword index
        - word_seq_len: number of original words
        - label_ids: label indices (one per word, NO -100!)
        """
        features = []
        unknown_labels = set()  # Track unknown labels for reporting

        for example in self.data:
            words = example["tokens"]
            # Support both "labels" and "tags" keys
            labels = example.get("labels") or example.get("tags", None)

            # Tokenize with is_split_into_words=True
            encoding = self.tokenizer(
                words,
                is_split_into_words=True,
                truncation=True if self.max_length else False,
                max_length=self.max_length,
                return_tensors=None  # We'll convert to tensors in collate_fn
            )

            # Build orig_to_tok_index: mapping from word index to first subword index
            word_ids = encoding.word_ids()
            orig_to_tok_index = []
            prev_word_idx = None

            for subword_idx, word_idx in enumerate(word_ids):
                if word_idx is None:  # Special tokens ([CLS], [SEP])
                    continue
                if word_idx != prev_word_idx:
                    # This is the first subword of a new word
                    orig_to_tok_index.append(subword_idx)
                    prev_word_idx = word_idx

            # Get actual word count (may be less than len(words) if truncation occurred)
            actual_word_count = len(orig_to_tok_index)
            
            # Truncate words and labels to match actual tokenized length
            words = words[:actual_word_count]
            if labels:
                labels = labels[:actual_word_count]
                # Handle unknown labels (labels not in training vocabulary)
                # Map them to 'O' (outside) or PAD if 'O' doesn't exist
                default_label_idx = self.label2idx.get('O', 0)  # Use PAD (0) if 'O' not found
                label_ids = []
                for label in labels:
                    if label in self.label2idx:
                        label_ids.append(self.label2idx[label])
                    else:
                        # Unknown label - map to 'O' or PAD
                        unknown_labels.add(label)
                        label_ids.append(default_label_idx)
            else:
                # For inference without labels
                label_ids = [0] * actual_word_count

            features.append({
                "input_ids": encoding["input_ids"],
                "attention_mask": encoding["attention_mask"],
                "orig_to_tok_index": orig_to_tok_index,
                "word_seq_len": actual_word_count,
                "label_ids": label_ids,
            })

        # Report unknown labels if any
        if unknown_labels:
            print(f"[Warning] Found {len(unknown_labels)} unknown label(s) not in training vocabulary: {sorted(unknown_labels)}")
            print(f"[Warning] These labels will be mapped to 'O' (outside) during evaluation")

        return features

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx]

    def collate_fn(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Collate batch of features into padded tensors.

        Returns:
            batch dict with:
            - subword_input_ids: (batch_size, max_subword_len)
            - attention_mask: (batch_size, max_subword_len)
            - orig_to_tok_index: (batch_size, max_word_len)
            - word_seq_lens: (batch_size,)
            - labels: (batch_size, max_word_len)
        """
        # Find max lengths
        max_subword_len = max(len(f["input_ids"]) for f in batch)
        max_word_len = max(f["word_seq_len"] for f in batch)

        # Prepare batch tensors
        batch_size = len(batch)

        subword_input_ids = torch.zeros(batch_size, max_subword_len, dtype=torch.long)
        attention_mask = torch.zeros(batch_size, max_subword_len, dtype=torch.long)
        orig_to_tok_index = torch.zeros(batch_size, max_word_len, dtype=torch.long)
        word_seq_lens = torch.zeros(batch_size, dtype=torch.long)
        labels = torch.zeros(batch_size, max_word_len, dtype=torch.long)

        for i, feature in enumerate(batch):
            # Subword-level
            subword_len = len(feature["input_ids"])
            subword_input_ids[i, :subword_len] = torch.tensor(feature["input_ids"])
            attention_mask[i, :subword_len] = torch.tensor(feature["attention_mask"])

            # Word-level
            word_len = feature["word_seq_len"]
            orig_to_tok_index[i, :word_len] = torch.tensor(feature["orig_to_tok_index"])
            word_seq_lens[i] = word_len
            labels[i, :word_len] = torch.tensor(feature["label_ids"])
            # Padding is already 0 (which maps to PAD label)

        return {
            "subword_input_ids": subword_input_ids,
            "attention_mask": attention_mask,
            "orig_to_tok_index": orig_to_tok_index,
            "word_seq_lens": word_seq_lens,
            "labels": labels
        }
