"""FT-Transformer for tabular data (Gorishniy et al., 2021, "Revisiting Deep Learning
Models for Tabular Data") (torch).

Every preprocessed feature becomes one token, and a learned [CLS] token is prepended:

    token_j = x_j * W_j + b_j          (per-feature weight and bias, d_token wide)
    [CLS, token_1 .. token_n] -> n_blocks x pre-norm TransformerEncoderLayer
    CLS output -> LayerNorm -> ReLU -> Linear(-> n_classes)

All features are numeric after preprocessing, so only the numerical tokenizer is needed.
Differences from the paper's reference model, kept small for CPU/T4 cost: a GELU
feed-forward instead of ReGLU, and every block keeps its first LayerNorm.

Training (class weights, early stopping on val macro-F1, seeding, persistence) is shared
with the 1D-CNN in ``models/torch_common.py``. The optimizer is AdamW with weight decay
on the linear and attention weights only (not on tokenizer, biases, norms or [CLS]), as in
the paper.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from torch import nn

from ids_shortcuts.models.registry import register
from ids_shortcuts.models.torch_common import TorchClassifier

if TYPE_CHECKING:
    from optuna.trial import Trial


class NumericalTokenizer(nn.Module):
    """Maps (batch, n_features) to (batch, n_features, d_token) with per-feature W and b."""

    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        bound = 1 / math.sqrt(d_token)
        self.weight = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n_features, d_token).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(-1) * self.weight + self.bias


class FTTransformerNetwork(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        d_token: int,
        n_blocks: int,
        n_heads: int,
        ffn_factor: float,
        attention_dropout: float,
        ffn_dropout: float,
    ):
        super().__init__()
        if d_token % n_heads != 0:
            raise ValueError("d_token must be divisible by n_heads")
        self.tokenizer = NumericalTokenizer(n_features, d_token)
        bound = 1 / math.sqrt(d_token)
        self.cls = nn.Parameter(torch.empty(1, 1, d_token).uniform_(-bound, bound))
        layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=int(d_token * ffn_factor),
            dropout=ffn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Attention dropout is separate from the feed-forward/residual dropout.
        layer.self_attn.dropout = attention_dropout
        self.encoder = nn.TransformerEncoder(layer, n_blocks, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(), nn.Linear(d_token, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)
        tokens = torch.cat([self.cls.expand(len(x), -1, -1), tokens], dim=1)
        return self.head(self.encoder(tokens)[:, 0])


@register("ft_transformer")
class FTTransformerModel(TorchClassifier):
    owner = "Devaansh"

    DEFAULTS: ClassVar[dict] = {
        "d_token": 64,
        "n_blocks": 3,
        "n_heads": 8,
        "ffn_factor": 4 / 3,
        "attention_dropout": 0.2,
        "ffn_dropout": 0.1,
        "lr": 1e-3,
        "weight_decay": 1e-5,
    }
    smoke_params: ClassVar[dict] = {
        "d_token": 16,
        "n_blocks": 1,
        "n_heads": 2,
        "max_epochs": 3,
        "patience": 2,
    }

    @classmethod
    def search_space(cls, trial: Trial) -> dict:
        return {
            "d_token": trial.suggest_categorical("d_token", [32, 64, 128]),
            "n_blocks": trial.suggest_int("n_blocks", 1, 4),
            "attention_dropout": trial.suggest_float("attention_dropout", 0.0, 0.5, step=0.1),
            "ffn_dropout": trial.suggest_float("ffn_dropout", 0.0, 0.5, step=0.1),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [512, 1024, 2048]),
        }

    def build_network(self, n_features: int, n_classes: int) -> nn.Module:
        hp = self.hp
        return FTTransformerNetwork(
            n_features=n_features,
            n_classes=n_classes,
            d_token=int(hp["d_token"]),
            n_blocks=int(hp["n_blocks"]),
            n_heads=int(hp["n_heads"]),
            ffn_factor=float(hp["ffn_factor"]),
            attention_dropout=float(hp["attention_dropout"]),
            ffn_dropout=float(hp["ffn_dropout"]),
        )

    def make_optimizer(self, net: nn.Module, hp: dict) -> torch.optim.Optimizer:
        decay, no_decay = [], []
        for name, param in net.named_parameters():
            is_weight_matrix = param.ndim == 2 and not name.startswith("tokenizer")
            (decay if is_weight_matrix else no_decay).append(param)
        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": float(hp["weight_decay"])},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=hp["lr"],
        )
