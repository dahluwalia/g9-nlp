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
        all_scores = self._calculate_all_scores(emissions)
        unlabeled_score = self._forward_unlabeled(all_scores, word_seq_lens)
        labeled_score = self._forward_labeled(all_scores, word_seq_lens, tags, mask)
        return unlabeled_score, labeled_score

    def _calculate_all_scores(self, emissions: torch.Tensor) -> torch.Tensor:
        """
        Combine emission scores with transition scores.

        Args:
            emissions: (batch_size, seq_len, label_size)

        Returns:
            all_scores: (batch_size, seq_len, label_size, label_size)
                       all_scores[b,t,i,j] = score of transitioning from label i to j at position t
        """
        batch_size, seq_len, _ = emissions.size()

        # Expand transitions to all positions
        # (label_size, label_size) -> (batch, seq_len, label_size, label_size)
        transition_scores = self.transition.view(1, 1, self.label_size, self.label_size).expand(
            batch_size, seq_len, self.label_size, self.label_size
        )

        # Expand emissions
        # (batch, seq_len, label_size) -> (batch, seq_len, 1, label_size)
        emission_scores = emissions.view(batch_size, seq_len, 1, self.label_size).expand(
            batch_size, seq_len, self.label_size, self.label_size
        )

        return transition_scores + emission_scores

    def _forward_unlabeled(self, all_scores: torch.Tensor, word_seq_lens: torch.Tensor) -> torch.Tensor:
        """
        Forward algorithm to calculate partition function (normalization term).

        Args:
            all_scores: (batch_size, max_seq_len, label_size, label_size)
            word_seq_lens: (batch_size,)

        Returns:
            Total score summed over batch
        """
        batch_size, seq_len, _, _ = all_scores.size()
        device = all_scores.device

        # alpha[b, t, j] = log sum of scores of all paths ending at label j at position t
        alpha = torch.zeros(batch_size, seq_len, self.label_size, device=device)

        # Initialize: first position comes from START
        alpha[:, 0, :] = all_scores[:, 0, self.start_idx, :]

        # Forward pass
        for t in range(1, seq_len):
            # alpha[b, t-1, i] -> expand to (batch, label_size, label_size)
            # all_scores[b, t, i, j]
            # Sum over previous labels i
            before_log_sum_exp = (
                alpha[:, t-1, :].view(batch_size, self.label_size, 1).expand(batch_size, self.label_size, self.label_size)
                + all_scores[:, t, :, :]
            )
            alpha[:, t, :] = torch.logsumexp(before_log_sum_exp, dim=1)

        # Get alpha at actual sequence end for each batch item
        # Gather along time dimension
        last_alpha = torch.gather(
            alpha,  # (batch, seq_len, label_size)
            1,  # dim
            word_seq_lens.view(batch_size, 1, 1).expand(batch_size, 1, self.label_size) - 1
        ).view(batch_size, self.label_size)

        # Add transition to STOP
        last_alpha += self.transition[:, self.stop_idx].view(1, self.label_size).expand(batch_size, self.label_size)

        # Log-sum-exp over final labels
        final_score = log_sum_exp_pytorch(last_alpha.view(batch_size, self.label_size, 1)).view(batch_size)

        return torch.sum(final_score)  # Sum over batch

    def _forward_labeled(self, all_scores: torch.Tensor, word_seq_lens: torch.Tensor,
                        tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Calculate score of the gold label sequence.

        Args:
            all_scores: (batch_size, seq_len, label_size, label_size)
            word_seq_lens: (batch_size,)
            tags: (batch_size, seq_len) - gold labels
            mask: (batch_size, seq_len)

        Returns:
            Total score summed over batch
        """
        batch_size, seq_len, _, _ = all_scores.shape

        # Extract scores for gold transitions
        # all_scores[b, t, :, tags[b, t]] gives scores of all transitions TO tags[b,t] at position t
        current_tag_scores = torch.gather(
            all_scores,
            3,  # dim - gather along last dimension
            tags.view(batch_size, seq_len, 1, 1).expand(batch_size, seq_len, self.label_size, 1)
        ).view(batch_size, seq_len, self.label_size)

        # Score from START to first tag
        start_scores = current_tag_scores[:, 0, self.start_idx]  # (batch_size,)

        # Scores for middle transitions (if seq_len > 1)
        if seq_len > 1:
            # current_tag_scores[b, t, tags[b, t-1]] = score from tags[t-1] to tags[t]
            middle_scores = torch.gather(
                current_tag_scores[:, 1:, :],  # (batch, seq_len-1, label_size)
                2,  # dim
                tags[:, :-1].view(batch_size, seq_len-1, 1)  # previous tags
            ).view(batch_size, seq_len-1)

        # Score from last tag to STOP
        end_tag_ids = torch.gather(tags, 1, word_seq_lens.view(batch_size, 1) - 1)
        stop_scores = torch.gather(
            self.transition[:, self.stop_idx].view(1, self.label_size).expand(batch_size, self.label_size),
            1,
            end_tag_ids
        ).view(batch_size)

        # Sum up all scores
        total_score = torch.sum(start_scores) + torch.sum(stop_scores)
        if seq_len > 1:
            # Only add middle scores where mask is True
            total_score += torch.sum(middle_scores * mask[:, 1:])

        return total_score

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
        all_scores = self._calculate_all_scores(emissions)
        return self._viterbi_decode(all_scores, word_seq_lens)

    def _viterbi_decode(self, all_scores: torch.Tensor, word_seq_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Viterbi algorithm for best path decoding.
        """
        batch_size, seq_len, _, _ = all_scores.shape
        device = all_scores.device

        # scores_record[b, t, j] = best score ending at label j at position t
        scores_record = torch.zeros(batch_size, seq_len, self.label_size, device=device)

        # idx_record[b, t, j] = best previous label to reach j at position t
        idx_record = torch.zeros(batch_size, seq_len, self.label_size, dtype=torch.long, device=device)

        # Initialize
        start_ids = torch.full((batch_size, self.label_size), self.start_idx, dtype=torch.long, device=device)
        scores_record[:, 0, :] = all_scores[:, 0, self.start_idx, :]
        idx_record[:, 0, :] = start_ids

        # Forward pass
        for t in range(1, seq_len):
            # scores_idx[b, i, j] = score of transitioning from i to j at position t
            scores_idx = (
                scores_record[:, t-1, :].view(batch_size, self.label_size, 1).expand(batch_size, self.label_size, self.label_size)
                + all_scores[:, t, :, :]
            )
            # Find best previous label for each current label
            idx_record[:, t, :] = torch.argmax(scores_idx, dim=1)
            scores_record[:, t, :] = torch.gather(scores_idx, 1, idx_record[:, t, :].view(batch_size, 1, self.label_size)).view(batch_size, self.label_size)

        # Get scores at actual sequence end
        last_scores = torch.gather(
            scores_record,
            1,
            word_seq_lens.view(batch_size, 1, 1).expand(batch_size, 1, self.label_size) - 1
        ).view(batch_size, self.label_size)

        # Add transition to STOP
        last_scores += self.transition[:, self.stop_idx].view(1, self.label_size).expand(batch_size, self.label_size)

        # Backtrack
        decode_idx = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
        decode_idx[:, 0] = torch.argmax(last_scores, dim=1)
        best_scores = torch.gather(last_scores, 1, decode_idx[:, 0].view(batch_size, 1))

        # Backtrack through the path
        mask = torch.ones_like(word_seq_lens, dtype=torch.long, device=device)
        for distance in range(seq_len - 1):
            # Get the index record at position (seq_len - distance - 1)
            gather_idx = torch.where(
                word_seq_lens - distance - 1 > 0,
                word_seq_lens - distance - 1,
                mask
            ).view(batch_size, 1, 1).expand(batch_size, 1, self.label_size)

            last_idx_record = torch.gather(idx_record, 1, gather_idx).view(batch_size, self.label_size)
            decode_idx[:, distance + 1] = torch.gather(last_idx_record, 1, decode_idx[:, distance].view(batch_size, 1)).view(batch_size)

        return best_scores, decode_idx
