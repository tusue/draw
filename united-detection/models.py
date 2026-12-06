"""TCN and single-layer Transformer forecasting with optional contrastive loss."""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.padding = 2 * dilation
        self.convs = nn.ModuleList(
            nn.Conv1d(channels, channels, 3, dilation=dilation, padding=self.padding)
            for _ in range(2)
        )

    def forward(self, x):
        residual = x
        for conv in self.convs:
            x = F.relu(conv(x)[..., :-self.padding])
        return x + residual


class Forecaster(nn.Module):
    def __init__(self, window, transformer=False, contrastive=False, multivariate=False):
        super().__init__()
        self.multivariate = multivariate
        self.tcn = nn.Sequential(nn.Conv1d(6 if multivariate else 1, 32, 1),
                                 *(ResidualBlock(32, 2**i) for i in range(7)))
        self.attention = None
        if transformer:
            self.position = nn.Parameter(torch.empty(window, 32))
            nn.init.normal_(self.position, std=0.02)
            self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
            self.norm1 = nn.LayerNorm(32)
            self.norm2 = nn.LayerNorm(32)
            self.feedforward = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 32))
        self.head = nn.Linear(32, 3 if multivariate else 1)
        self.cross_head = nn.Linear(32, 3) if multivariate else None
        self.project = (nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32))
                        if contrastive else None)

    def encode(self, x, hidden=None):
        if self.multivariate:
            visible = torch.ones_like(x[:, :1])
            if hidden is not None:
                visible.scatter_(2, hidden[:, None, None], 0)
            inputs = torch.cat((x * visible, visible.expand_as(x)), dim=2).transpose(1, 2)
        else:
            inputs = x.unsqueeze(1)
        sequence = self.tcn(inputs).transpose(1, 2)
        if self.attention is None:
            return sequence[:, -1]
        sequence = sequence + self.position
        # A single encoder layer needs only its final query for this forecast.
        last = sequence[:, -1:]
        attended, _ = self.attention(last, sequence, sequence, need_weights=False)
        hidden = self.norm1(last + attended)
        return self.norm2(hidden + self.feedforward(hidden))[:, 0]

    def forward(self, x):
        return self.head(self.encode(x)).squeeze(-1)

    def cross_prediction(self, current_window, hidden):
        encoded = self.encode(current_window, hidden)
        return self.cross_head(encoded).gather(1, hidden[:, None]).squeeze(1)

    def contrastive_loss(self, x, file_ids, rows, rng):
        views = torch.cat((x, x), dim=0)
        noise = torch.randn(views.shape, device=x.device, generator=rng)
        embeddings = F.normalize(self.project(self.encode(views + 0.02 * noise)).float(), dim=1)
        logits = embeddings @ embeddings.T / 0.2
        files = file_ids.repeat(2)
        positions = rows.repeat(2)
        overlap = (files[:, None] == files) & ((positions[:, None] - positions).abs() < x.shape[1])
        indices = torch.arange(len(views), device=x.device)
        positives = (indices + len(x)) % len(views)
        overlap[indices, positives] = False
        return F.cross_entropy(logits.masked_fill(overlap, -torch.inf), positives)
