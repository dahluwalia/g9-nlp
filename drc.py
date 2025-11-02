# drc.py
import torch
import torch.nn as nn

class DRC(nn.Module):
    """Score (attribute, product_type) plausibility."""
    def __init__(self, hidden_size=768, p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2*hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p),
            nn.Linear(128, 1)  # raw logit
        )

    def forward(self, attr_vec, prod_vec):
        x = torch.cat([attr_vec, prod_vec], dim=-1)  # [B, 2H]
        return self.net(x).squeeze(-1)               # [B] logit
