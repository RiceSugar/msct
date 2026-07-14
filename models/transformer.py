import torch
from torch import nn


class TransformerModel(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_dim: int = 64, input_len: int = 90):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, input_len, hidden_dim))
        layer = nn.TransformerEncoderLayer(
            hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4,
            dropout=0.15, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Linear(hidden_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_projection(x) + self.position[:, :x.size(1)]
        return self.head(self.encoder(z).mean(dim=1))
