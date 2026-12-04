"""ORIEON model definitions — Hybrid GRN-MLP project (lagged feature table).

All models read the SAME lagged feature table (one row per day, variable-major
lag columns: v1_lag1..v1_lag20, v2_lag1.., ...). Same environment for all:

  - LightGBM / RandomForest / MLP / GRN read the flat row directly.
  - LSTM reads the same lag columns reshaped as a sequence:
    (n_vars, n_lags) -> (n_lags, n_vars), oldest lag first.
  - Hybrid-GRN-MLP: GRN branch + MLP branch blended by a learned gate,
    out = w * GRN + (1 - w) * MLP.
  - Hybrid-GRN-LSTM: GRN branch + LSTM branch blended by a learned gate.

Target: next-day closing price (scaled).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

HIDDEN = 64
N_LAGS = 6  # lags 1, 2, 3, 5, 10, 20


def make_head(in_dim: int) -> nn.Sequential:
    """Shared prediction head."""
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_dim, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )


def flat_to_sequence(x: torch.Tensor, n_vars: int, n_lags: int = N_LAGS) -> torch.Tensor:
    """(B, n_vars*n_lags) variable-major flat row -> (B, n_lags, n_vars)
    sequence ordered oldest -> newest lag."""
    b = x.shape[0]
    seq = x.reshape(b, n_vars, n_lags).flip(dims=[2])  # lag20 ... lag1
    return seq.transpose(1, 2)                          # (B, n_lags, n_vars)


# ---------------------------------------------------------------------------
# Benchmarks — deep
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Flat lag row -> Linear(-,128) -> ReLU -> Dropout(0.2)
    -> Linear(128,64) -> ReLU -> head."""

    def __init__(self, n_inputs: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.head = make_head(64)

    def forward(self, x):  # x: (B, n_inputs)
        return self.head(self.net(x)).squeeze(-1)


class LSTMModel(nn.Module):
    """Reads the same lag columns as a sequence: (B, n_lags, n_vars),
    last time step -> head."""

    def __init__(self, n_vars: int, n_lags: int = N_LAGS, hidden: int = HIDDEN):
        super().__init__()
        self.n_vars = n_vars
        self.n_lags = n_lags
        self.rnn = nn.LSTM(n_vars, hidden, batch_first=True)
        self.head = make_head(hidden)

    def forward(self, x):  # x: (B, n_vars*n_lags) flat
        seq = flat_to_sequence(x, self.n_vars, self.n_lags)
        out, _ = self.rnn(seq)
        return self.head(out[:, -1]).squeeze(-1)


# ---------------------------------------------------------------------------
# GRN building blocks
# ---------------------------------------------------------------------------
class GLU(nn.Module):
    """Gated Linear Unit: split into (a, b); output a * sigmoid(b)."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, 2 * dim)

    def forward(self, x):
        a, b = self.fc(x).chunk(2, dim=-1)
        return a * torch.sigmoid(b)


class GRNBlock(nn.Module):
    """Gated Residual Network block:

        h = ELU(W1 x);  h = Dropout(ELU(W2 h))
        out = LayerNorm(x + GLU(h))

    The GLU gate decides per sample how much of the transformed signal to
    let through — suppressing noisy features in calm regimes and amplifying
    them during news shocks.
    """

    def __init__(self, dim: int, hidden: int = HIDDEN, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.glu = GLU(dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = F.elu(self.fc1(x))
        h = self.drop(F.elu(self.fc2(h)))
        return self.norm(x + self.glu(h))


class GRNStack(nn.Module):
    """Input projection + 2 stacked GRN blocks (shared by GRN and hybrids)."""

    def __init__(self, n_inputs: int, hidden: int = HIDDEN):
        super().__init__()
        self.in_proj = nn.Linear(n_inputs, hidden)
        self.grn1 = GRNBlock(hidden, hidden)
        self.grn2 = GRNBlock(hidden, hidden)

    def forward(self, flat):
        return self.grn2(self.grn1(F.elu(self.in_proj(flat))))


class GRNModel(nn.Module):
    """Standalone Gated Residual Network (benchmark)."""

    def __init__(self, n_inputs: int, hidden: int = HIDDEN):
        super().__init__()
        self.stack = GRNStack(n_inputs, hidden)
        self.head = make_head(hidden)

    def forward(self, x):  # x: (B, n_inputs)
        return self.head(self.stack(x)).squeeze(-1)


# ---------------------------------------------------------------------------
# Proposed hybrids — dynamic gated blending
# ---------------------------------------------------------------------------
class HybridGRNMLP(nn.Module):
    """Proposed hybrid: GRN branch + MLP branch, blended by a per-sample
    learned gate:  out = w * GRN + (1 - w) * MLP."""

    def __init__(self, n_inputs: int, hidden: int = HIDDEN):
        super().__init__()
        self.grn_stack = GRNStack(n_inputs, hidden)
        self.grn_out = nn.Linear(hidden, 1)
        self.mlp = nn.Sequential(
            nn.Linear(n_inputs, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.mlp_out = nn.Linear(64, 1)
        self.gate = nn.Sequential(nn.Linear(n_inputs, 1), nn.Sigmoid())

    def forward(self, x):  # x: (B, n_inputs)
        g = self.grn_out(self.grn_stack(x))
        m = self.mlp_out(self.mlp(x))
        w = self.gate(x)
        return (w * g + (1.0 - w) * m).squeeze(-1)


class HybridGRNLSTM(nn.Module):
    """Second hybrid: GRN branch (flat) + LSTM branch (lag sequence),
    blended by a per-sample learned gate:  out = w * GRN + (1 - w) * LSTM."""

    def __init__(self, n_vars: int, n_lags: int = N_LAGS, hidden: int = HIDDEN):
        super().__init__()
        self.n_vars = n_vars
        self.n_lags = n_lags
        n_inputs = n_vars * n_lags
        self.grn_stack = GRNStack(n_inputs, hidden)
        self.grn_out = nn.Linear(hidden, 1)
        self.rnn = nn.LSTM(n_vars, hidden, batch_first=True)
        self.lstm_out = nn.Linear(hidden, 1)
        self.gate = nn.Sequential(nn.Linear(n_inputs, 1), nn.Sigmoid())

    def forward(self, x):  # x: (B, n_vars*n_lags) flat
        g = self.grn_out(self.grn_stack(x))
        seq = flat_to_sequence(x, self.n_vars, self.n_lags)
        out, _ = self.rnn(seq)
        m = self.lstm_out(out[:, -1])
        w = self.gate(x)
        return (w * g + (1.0 - w) * m).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
