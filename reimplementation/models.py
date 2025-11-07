# models.py
import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel

class BertCRF(nn.Module):
    """
    Encoder (HF) -> Linear (emissions) -> CRF (sequence constraints + Viterbi)
    Caller is responsible for building the decode mask (e.g., first-subword-only).
    """
    def __init__(self, model_name: str, num_tags: int, illegal_transitions=None, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hid = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hid, num_tags)  # emissions per token
        self.crf = CRF(num_tags, batch_first=True)

        # Optionally hard-mask illegal BIO transitions
        if illegal_transitions:
            with torch.no_grad():
                for i, j in illegal_transitions:
                    self.crf.transitions.data[i, j] = -1e4  # effectively impossible

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        H = self.dropout(out.last_hidden_state)        # [B, T, H]
        emissions = self.classifier(H)                 # [B, T, num_tags]

        if labels is not None:
            # Mask out positions where labels == -100 (specials/subwords)
            valid_mask = (labels != -100)              # [B, T] bool
            # torchcrf requires first timestep True; force it and map -100 -> 0 (O)
            valid_mask[:, 0] = True
            safe_labels = labels.clone()
            safe_labels[safe_labels < 0] = 0
            loss = -self.crf(emissions, safe_labels, mask=valid_mask, reduction="mean")
            return {"loss": loss, "emissions": emissions, "H": H}

        # No decoding here; caller should pass an explicit mask to decode()
        return {"emissions": emissions, "H": H}

    def decode(self, emissions, mask):
        """
        Viterbi decode with a caller-provided boolean mask.
        E.g., use first-subword-only mask that mirrors training.
        """
        return self.crf.decode(emissions, mask=mask)
