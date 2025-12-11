import json
from pathlib import Path
from typing import Dict, List, Optional
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

class MAVEDataset(Dataset):
    """
    Dataset class for MAVE (Multi-source Attribute Value Extraction).

    Formats data as QA: [CLS] category [SEP] attribute_key [SEP] paragraphs [SEP]
    Creates binary token-level labels (0=background, 1=evidence).
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.jsonl_path = jsonl_path

        # Check if model uses token_type_ids (BERT does, RoBERTa doesn't)
        self.use_token_type_ids = (hasattr(tokenizer, "model_max_length") and
                                   tokenizer.model_max_length is not None and
                                    "roberta" not in tokenizer.name_or_path.lower() and
                                     "gpt" not in tokenizer.name_or_path.lower())
        

        # Build index: store byte offset for each line (memory-efficient)
        self.line_offsets = []
        with open(jsonl_path, "rb") as f:
            offset = 0
            for line in f:
                self.line_offsets.append(offset)
                offset += len(line)
        
        self.num_examples = len(self.line_offsets)
    
    def __len__(self) -> int:
        return self.num_examples
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Read single line from disk using byte offset
        with open(self.jsonl_path, "rb") as f:
            f.seek(self.line_offsets[idx])
            line = f.readline()
        
        example = json.loads(line.decode("utf-8"))

        # Extract fields:
        category = example["category"]
        attribute = example["attributes"][0] # Assume flattened: Only 1 attribute per example
        attribute_key = attribute["key"]
        evidences = attribute.get("evidences", [])

        # Build query: category + attribute_key
        query_text = f"{category} {self.tokenizer.sep_token} {attribute_key}"

        # Build context: concatenate all paragraphs
        paragraph_texts = [para["text"] for para in example["paragraphs"]]
        context_text = " ".join(paragraph_texts)

        # Tokenize query and context separately to track positions
        query_encoding = self.tokenizer(
            query_text,
            add_special_tokens=False,
            return_offsets_mapping=False,
            truncation=True,
            max_length=self.max_length
        )

        context_encoding = self.tokenizer(
            context_text,
            add_special_tokens=False,
            return_offsets_mapping=True, # need this for label mapping
            truncation=True,
            max_length=self.max_length
        )

        # Build full sequence: [CLS] query [SEP] context [SEP]
        input_ids = (
            [self.tokenizer.cls_token_id] +
            query_encoding["input_ids"] +
            [self.tokenizer.sep_token_id] +
            context_encoding["input_ids"] +
            [self.tokenizer.sep_token_id] 
        )

        # Build token_type_ids (segment IDs)
        # 0 for [CLS] + query + [SEP], 1 for context + [SEP]
        query_length = 1 + len(query_encoding["input_ids"]) + 1
        context_length = len(context_encoding["input_ids"]) + 1
        token_type_ids = [0] * query_length + [1] * context_length

        # Truncate if needed (keep query, truncate context)
        if len(input_ids) > self.max_length:
            # keep: [CLS] query [SEP]
            keep_query = input_ids[:query_length]
            keep_query_token_types = token_type_ids[:query_length]

            # Truncate context
            remaining_space = self.max_length - query_length
            truncated_context = input_ids[query_length:query_length + remaining_space - 1]
            truncated_context_token_types = token_type_ids[query_length:query_length + remaining_space - 1]

            # Add final [SEP]
            input_ids = keep_query + truncated_context + [self.tokenizer.sep_token_id]
            token_type_ids = keep_query_token_types + truncated_context_token_types + [1]

            # Update context encoding offset mapping
            context_encoding["offset_mapping"] = context_encoding["offset_mapping"][:remaining_space - 1]
        
        # Create labels (all 0s initially)
        labels = [0] * len(input_ids)

        # Map character-level evidences to token-level labels
        # Evidences are in the CONTEXT part only
        context_start_idx = query_length # Position where context tokens start

        for evidence in evidences:
            # Each evidence has: value, pid, begin, end
            pid = evidence["pid"]
            char_begin = evidence["begin"]
            char_end = evidence["end"]

            # Find which paragraph this evidence belongs to
            # Need to calculate character offset based on paragraph concatenation
            char_offset = 0
            for i, para in enumerate(example["paragraphs"]):
                para_text = para["text"]
                if i < pid:
                    char_offset += len(para_text) + 1 # +1 for space separator
                elif i == pid:
                    # This is the target paragraph
                    # Adjust evidence positions
                    adjusted_begin = char_offset + char_begin
                    adjusted_end = char_offset + char_end

                    # Find corresponding tokens using offset_mapping:
                    for token_idx, (offset_begin, offset_end) in enumerate(context_encoding["offset_mapping"]):
                        if offset_begin >= adjusted_begin and offset_end <= adjusted_end:
                            # This token is part of the evidence
                            labels[context_start_idx + token_idx] = 1
                    break
        
        # Create attention mask
        attention_mask = [1] * len(input_ids)

        # Pad to max length
        padding_length = self.max_length - len(input_ids)
        input_ids = input_ids + [self.tokenizer.pad_token_id] * padding_length
        attention_mask = attention_mask + [0] * padding_length
        token_type_ids = token_type_ids + [0] * padding_length
        labels = labels + [-100] * padding_length # -100 is ignored by loss

        output = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

        if self.use_token_type_ids:
            output["token_type_ids"] = torch.tensor(token_type_ids, dtype=torch.long)

        return output

