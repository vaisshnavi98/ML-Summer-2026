"""
src/model.py — ML Cache Replacement Predictor Models

Complete the TODOs during Days 34–43.
Do not copy-paste from the internet — build this yourself.
Every line should be something you can explain in an interview.
"""

import torch
import torch.nn as nn
import math


class LSTMCachePredictor(nn.Module):
    """
    Predicts probability of cache hit given the last N memory accesses.

    Input:  (batch_size, seq_len, num_features)
    Output: (batch_size, 1) — P(cache hit)

    Used as the decision engine in MLCache policy.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # TODO Day 34: Initialize LSTM
        # Hint: nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.lstm = None

        # TODO Day 34: Initialize output head
        # Linear(hidden_size, 1) → Sigmoid
        self.fc = None
        self.sigmoid = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_size)
        returns: (batch, 1) probabilities
        """
        # TODO Day 34: forward pass
        # 1. Pass x through self.lstm → (output, (h_n, c_n))
        # 2. Take the last timestep: output[:, -1, :]
        # 3. Pass through self.fc and self.sigmoid
        raise NotImplementedError("Complete Day 34")

    def predict_eviction_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns the probability of REUSE (high = keep, low = evict).
        Lower score = better candidate for eviction.
        """
        with torch.no_grad():
            return self.forward(x)


class MLPCachePredictor(nn.Module):
    """
    Faster but less accurate alternative to LSTM.
    Used in Day 37 latency comparison.

    Input:  (batch_size, window_size * num_features) — flattened window
    Output: (batch_size, 1)
    """

    def __init__(self, input_size: int, hidden_sizes: list = [64, 32]):
        super().__init__()

        # TODO Day 37: Build MLP using nn.Sequential
        # Layers: input_size → hidden_sizes[0] → ReLU → hidden_sizes[1] → ReLU → 1 → Sigmoid
        self.net = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO Day 37
        raise NotImplementedError("Complete Day 37")


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for transformer-based predictor.
    Bonus implementation — not required but impressive.
    """

    def __init__(self, d_model: int, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerCachePredictor(nn.Module):
    """
    Bonus: Transformer-based predictor.
    Compare against LSTM in your report.
    Why might attention help? Because reuse patterns have long-range dependencies.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        # TODO Bonus: Implement transformer predictor
        # Hint: nn.TransformerEncoder + PositionalEncoding above
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Bonus implementation")
