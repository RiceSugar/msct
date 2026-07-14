import torch
from torch import nn


class MSCTModel(nn.Module):
    def __init__(self, input_dim: int, horizon: int, hidden_dim: int = 64, input_len: int = 90):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, input_len, hidden_dim))
        self.convolutions = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim, kernel, padding=kernel // 2, groups=4)
            for kernel in (3, 7, 15)
        ])
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 3, hidden_dim), nn.Sigmoid())
        self.fusion = nn.Linear(hidden_dim * 3, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, nhead=4, dim_feedforward=hidden_dim * 4,
            dropout=0.10, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.trend_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, horizon)
        )
        self.season_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, horizon)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_projection(x) + self.position[:, :x.size(1)]
        multi_scale = torch.cat([
            convolution(z.transpose(1, 2)).transpose(1, 2)
            for convolution in self.convolutions
        ], dim=-1)
        z = self.encoder(z + self.gate(multi_scale) * self.fusion(multi_scale))
        return self.trend_head(z.mean(dim=1)) + self.season_head(z[:, -1])
