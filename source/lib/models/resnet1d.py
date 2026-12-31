import torch
import torch.nn as nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels, kernel=7, dropout=0.0):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)


class ResNet1D(nn.Module):
    def __init__(self, in_channels, channels=32, depth=3, dropout=0.2, kernel=7):
        super().__init__()
        if depth < 1:
            raise ValueError('depth must be >= 1')

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            *[_ResidualBlock(channels, kernel=kernel, dropout=dropout) for _ in range(depth)]
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(h)
        logits = self.head(h).squeeze(-1)
        return torch.sigmoid(logits)