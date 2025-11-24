"""
BERT-CRF model adapted from pytorch_neural_crf.
Key fix: Operates on WORD-LEVEL representations, not subwords.
"""
import torch
import torch.nn as nn
from transformers import AutoModel
from crf import LinearCRF, START_TAG, STOP_TAG, PAD
from typing import Tuple, Union


class BertCRF(nn.Module):
    """
    BERT + CRF for Named Entity Recognition.

    Key difference from our previous implementation:
    - Extracts WORD-LEVEL embeddings from BERT subword outputs
    - CRF operates on clean word sequences (no -100 masking!)
    """

    def __init__(self, bert_model_name: str, label2idx: dict, idx2labels: list,
                 add_bio_constraint: bool = True, dropout: float = 0.1):
        super(BertCRF, self).__init__()

        self.label2idx = label2idx
        self.idx2labels = idx2labels
        self.label_size = len(label2idx)
        self.pad_idx = label2idx[PAD]

        # BERT encoder
        print(f"[Model Info] Loading BERT model: {bert_model_name}")
        self.bert = AutoModel.from_pretrained(bert_model_name, return_dict=True)
        # Enable gradient checkpointing to save memory
        if hasattr(self.bert, 'gradient_checkpointing_enable'):
            self.bert.gradient_checkpointing_enable()
            print("[Model Info] Gradient checkpointing enabled for memory efficiency")
        self.hidden_size = self.bert.config.hidden_size

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Linear layer to project BERT output to label scores
        self.classifier = nn.Linear(self.hidden_size, self.label_size)

        # CRF layer
        self.crf = LinearCRF(
            label_size=self.label_size,
            label2idx=label2idx,
            idx2labels=idx2labels,
            add_bio_constraint=add_bio_constraint
        )

    def _extract_word_embeddings(self, subword_embeddings: torch.Tensor,
                                 orig_to_tok_index: torch.Tensor) -> torch.Tensor:
        """
        Extract word-level embeddings from subword embeddings.

        This is the KEY FIX: We gather only the first subword embedding for each word.

        Args:
            subword_embeddings: (batch_size, subword_seq_len, hidden_size)
            orig_to_tok_index: (batch_size, word_seq_len) - indices of first subword for each word

        Returns:
            word_embeddings: (batch_size, word_seq_len, hidden_size)
        """
        batch_size, _, hidden_size = subword_embeddings.size()
        _, word_seq_len = orig_to_tok_index.size()

        # Use gather to select embeddings at orig_to_tok_index positions
        # orig_to_tok_index: (batch, word_seq_len) -> (batch, word_seq_len, 1) -> (batch, word_seq_len, hidden_size)
        word_embeddings = torch.gather(
            subword_embeddings,
            1,  # gather along sequence dimension
            orig_to_tok_index.unsqueeze(-1).expand(batch_size, word_seq_len, hidden_size)
        )

        return word_embeddings

    def _create_mask(self, word_seq_lens: torch.Tensor, max_len: int) -> torch.Tensor:
        """
        Create a simple mask for valid word positions.

        Args:
            word_seq_lens: (batch_size,) - actual word sequence lengths
            max_len: maximum sequence length in batch

        Returns:
            mask: (batch_size, max_len) - True for valid positions
        """
        batch_size = word_seq_lens.size(0)
        device = word_seq_lens.device

        # Create a range tensor [0, 1, 2, ..., max_len-1]
        positions = torch.arange(max_len, device=device).unsqueeze(0).expand(batch_size, max_len)

        # positions < word_seq_lens gives True for valid positions
        mask = positions < word_seq_lens.unsqueeze(1)

        return mask

    def forward(self, subword_input_ids: torch.Tensor, orig_to_tok_index: torch.Tensor,
                attention_mask: torch.Tensor, word_seq_lens: torch.Tensor,
                labels: torch.Tensor = None) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.

        Args:
            subword_input_ids: (batch_size, subword_seq_len) - BERT subword token IDs
            orig_to_tok_index: (batch_size, word_seq_len) - mapping from word to first subword position
            attention_mask: (batch_size, subword_seq_len) - attention mask for BERT
            word_seq_lens: (batch_size,) - actual word sequence lengths (not subword!)
            labels: (batch_size, word_seq_len) - gold label indices (one per WORD, no -100!)

        Returns:
            If training (labels provided): loss (scalar)
            If inference: (best_scores, predicted_labels)
        """
        # Get BERT subword embeddings
        bert_output = self.bert(input_ids=subword_input_ids, attention_mask=attention_mask)
        subword_embeddings = bert_output.last_hidden_state  # (batch, subword_len, hidden)

        # Extract word-level embeddings (KEY FIX!)
        word_embeddings = self._extract_word_embeddings(subword_embeddings, orig_to_tok_index)

        # Apply dropout
        word_embeddings = self.dropout(word_embeddings)

        # Get emission scores for each word
        emissions = self.classifier(word_embeddings)  # (batch, word_len, label_size)

        # Create mask for valid word positions
        batch_size, word_seq_len, _ = emissions.size()
        mask = self._create_mask(word_seq_lens, word_seq_len)

        if labels is not None:
            # Training: compute CRF loss
            unlabeled_score, labeled_score = self.crf(
                emissions=emissions,
                word_seq_lens=word_seq_lens,
                tags=labels,
                mask=mask
            )
            # Loss = unlabeled_score - labeled_score (negative log-likelihood)
            # This is already summed over the batch, so we return it directly
            loss = unlabeled_score - labeled_score
            return loss
        else:
            # Inference: decode with Viterbi
            best_scores, best_paths = self.crf.decode(emissions, word_seq_lens)
            return best_scores, best_paths

    def predict(self, subword_input_ids: torch.Tensor, orig_to_tok_index: torch.Tensor,
                attention_mask: torch.Tensor, word_seq_lens: torch.Tensor) -> torch.Tensor:
        """
        Predict labels for input.

        Returns:
            predicted_labels: (batch_size, word_seq_len) - predicted label indices
        """
        with torch.no_grad():
            _, pred_labels = self.forward(
                subword_input_ids=subword_input_ids,
                orig_to_tok_index=orig_to_tok_index,
                attention_mask=attention_mask,
                word_seq_lens=word_seq_lens,
                labels=None
            )
        return pred_labels
