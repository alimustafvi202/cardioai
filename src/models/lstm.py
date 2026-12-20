"""LSTM ECG sequence comparator."""

import torch
from torch import nn


class ECG_LSTM(nn.Module):
    def __init__(self, input_length: int, num_classes: int = 5,
                 hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.input_length = input_length
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])
