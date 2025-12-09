"""
Linear CRF implementation adapted from pytorch_neural_crf.
Simplified for BERT-NER with BIO tagging.
"""
import torch
import torch.nn as nn
from typing import Tuple


START_TAG = "<START>"
STOP_TAG = "<STOP>"
PAD = "<PAD>"


def log_sum_exp_pytorch(vec: torch.Tensor) -> torch.Tensor:
    """
    Calculate log sum exp in a numerically stable way.
    vec: shape (batch_size, label_size, 1)
    """
    max_score, _ = torch.max(vec, 1, keepdim=True)
    return max_score + torch.log(torch.sum(torch.exp(vec - max_score), 1, keepdim=True))


class LinearCRF(nn.Module):
    """
    Linear-chain CRF for sequence labeling.
    """
    def __init__(self, label_size: int, label2idx: dict, idx2labels: list, add_bio_constraint: bool = True):
        super(LinearCRF, self).__init__()

        self.label_size = label_size
        self.label2idx = label2idx
        self.idx2labels = idx2labels
        self.start_idx = self.label2idx[START_TAG]
        self.stop_idx = self.label2idx[STOP_TAG]
        self.pad_idx = self.label2idx[PAD]

        # Initialize transition matrix
        init_transition = torch.randn(self.label_size, self.label_size)

        # Set impossible transitions to very negative number
        init_transition[:, self.start_idx] = -10000.0  # Nothing can go to START
        init_transition[self.stop_idx, :] = -10000.0   # STOP cannot go anywhere
        init_transition[:, self.pad_idx] = -10000.0    # Nothing can go to PAD
        init_transition[self.pad_idx, :] = -10000.0    # PAD cannot go anywhere

        if add_bio_constraint:
            self._add_bio_constraints(init_transition)

        self.transition = nn.Parameter(init_transition)

    def _add_bio_constraints(self, transition: torch.Tensor):
        """Add BIO tagging constraints."""
        print("[Info] Adding BIO constraints")

        for prev_label in self.idx2labels:
            if prev_label in [START_TAG, STOP_TAG, PAD]:
                continue

            for next_label in self.idx2labels:
                if next_label in [START_TAG, STOP_TAG, PAD]:
                    continue

                # O cannot go to I-*
                if prev_label == "O" and next_label.startswith("I-"):
                    transition[self.label2idx[prev_label], self.label2idx[next_label]] = -10000.0

                # I-X can only go to I-X or O or B-*
                if prev_label.startswith("I-"):
                    entity_type = prev_label[2:]
                    if next_label.startswith("I-") and next_label[2:] != entity_type:
                        # I-PER cannot go to I-LOC
                        transition[self.label2idx[prev_label], self.label2idx[next_label]] = -10000.0

        # Sequence cannot start with I-*
        for label in self.idx2labels:
            if label.startswith("I-"):
                transition[self.start_idx, self.label2idx[label]] = -10000.0

        # Sequence cannot end with I-* (should end with O or B-*)
        # Actually in BIO, sequences can end with I-*, so we don't add this constraint

    def forward(self, emissions: torch.Tensor, word_seq_lens: torch.Tensor,
                tags: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate negative log-likelihood loss.

        Args:
            emissions: (batch_size, max_seq_len, label_size) - emission scores from encoder
            word_seq_lens: (batch_size,) - actual sequence lengths
            tags: (batch_size, max_seq_len) - gold label indices
            mask: (batch_size, max_seq_len) - mask for valid positions

        Returns:
            unlabeled_score: partition function (normalization)
            labeled_score: score of gold sequence
        """
        unlabeled_score = self._forward_unlabeled(emissions, mask)
        labeled_score = self._forward_labeled(emissions, word_seq_lens, tags, mask)
        return unlabeled_score, labeled_score

    def _forward_unlabeled(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Memory-efficient forward algorithm to calculate the partition function.
        Avoids materializing (batch, label_size, label_size) tensors.
        """
        batch_size, seq_len, label_size = emissions.size()
        mask = mask.float()

        # Initialize: score[b, j] = log prob of ending at label j
        score = self.transition[self.start_idx, :].view(1, label_size) + emissions[:, 0]

        for t in range(1, seq_len):
            # Compute next_score[j] = logsumexp_i(score[i] + transition[i,j] + emission[j])
            # Without materializing the full (batch, label_size, label_size) tensor
            next_score = torch.zeros(batch_size, label_size, device=emissions.device, dtype=emissions.dtype)
            
            # For each next label j, compute logsumexp over all previous labels i
            # This is more memory efficient than broadcasting
            for j in range(label_size):
                # score[:, i] + transition[i, j] for all i
                prev_scores = score + self.transition[:, j].view(1, label_size)  # (batch, label_size)
                next_score[:, j] = torch.logsumexp(prev_scores, dim=1) + emissions[:, t, j]
                # Clear intermediate tensor immediately
                del prev_scores
            
            # Apply mask: only update score where mask is True
            mask_t = mask[:, t].unsqueeze(1)
            score = mask_t * next_score + (1.0 - mask_t) * score
            # Clear next_score to free memory
            del next_score

        # Add transition to STOP and compute final log-sum-exp
        score = score + self.transition[:, self.stop_idx].view(1, label_size)
        final_score = torch.logsumexp(score, dim=1)
        return torch.sum(final_score)

    def _forward_labeled(self, emissions: torch.Tensor, word_seq_lens: torch.Tensor,
                         tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Calculate the score of the gold sequence without materializing all transitions.
        """
        batch_size, seq_len, _ = emissions.size()
        device = emissions.device
        score = torch.zeros(batch_size, device=device)

        start_tags = torch.full((batch_size, 1), self.start_idx, dtype=torch.long, device=device)
        tags = torch.cat([start_tags, tags], dim=1)
        mask = mask.float()

        for t in range(seq_len):
            current_tag = tags[:, t + 1]
            prev_tag = tags[:, t]

            emission_score = torch.gather(emissions[:, t, :], 1, current_tag.unsqueeze(1)).squeeze(1)
            transition_score = self.transition[prev_tag, current_tag]
            score += (emission_score + transition_score) * mask[:, t]

        last_tag = torch.gather(tags[:, 1:], 1, (word_seq_lens - 1).unsqueeze(1)).squeeze(1)
        score += self.transition[last_tag, self.stop_idx]

        return torch.sum(score)

    def decode(self, emissions: torch.Tensor, word_seq_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Viterbi decoding to find best label sequence.

        Args:
            emissions: (batch_size, max_seq_len, label_size)
            word_seq_lens: (batch_size,)

        Returns:
            best_scores: (batch_size,)
            best_paths: (batch_size, max_seq_len) - predicted label indices
        """
        return self._viterbi_decode(emissions, word_seq_lens)

    def _viterbi_decode(self, emissions: torch.Tensor, word_seq_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Memory-efficient Viterbi decoding without materializing large tensors.
        """
        batch_size, seq_len, label_size = emissions.size()
        device = emissions.device

        score = self.transition[self.start_idx, :].view(1, label_size) + emissions[:, 0]
        history = []
        mask = torch.arange(seq_len, device=device).unsqueeze(0) < word_seq_lens.unsqueeze(1)

        for t in range(1, seq_len):
            # Compute max over previous states without materializing full tensor
            next_score = torch.zeros(batch_size, label_size, device=device, dtype=emissions.dtype)
            next_path = torch.zeros(batch_size, label_size, dtype=torch.long, device=device)
            
            for j in range(label_size):
                # For each next label j, find best previous label i
                prev_scores = score + self.transition[:, j].view(1, label_size)  # (batch, label_size)
                next_score[:, j], next_path[:, j] = torch.max(prev_scores, dim=1)
            
            next_score = next_score + emissions[:, t]
            history.append(next_path)

            valid = mask[:, t].unsqueeze(1)
            score = torch.where(valid, next_score, score)

        score = score + self.transition[:, self.stop_idx].view(1, label_size)
        best_scores, best_last_tag = torch.max(score, dim=1)

        best_paths = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
        best_paths[:, -1] = best_last_tag

        for t in range(seq_len - 2, -1, -1):
            next_tag = best_paths[:, t + 1].unsqueeze(1)
            best_tag = torch.gather(history[t], 1, next_tag).squeeze(1)
            valid = mask[:, t + 1]
            best_paths[:, t] = torch.where(valid, best_tag, best_paths[:, t + 1])

        # Zero-out padding positions for clarity
        best_paths = best_paths * mask.long()

        return best_scores, best_paths
