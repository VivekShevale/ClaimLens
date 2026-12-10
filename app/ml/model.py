"""BiLSTM claim filter: the network and a loader for saved checkpoints."""

import json
import pickle
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from app.constants import PAD_ID, UNK_ID
from app.exceptions import ModelUnavailableError
from app.ml.tokenizer import tokenize
from app.utils.log_utils import LogUtils

logger = LogUtils.get_logger(__name__)


class BiLSTMClassifier(nn.Module):
    """Embedding -> BiLSTM -> mean and max pooling -> linear."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.embed_dropout = nn.Dropout(dropout / 2)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2 * 2, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed_dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != PAD_ID).unsqueeze(-1)
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        max_pool = out.masked_fill(~mask, -1e4).max(1).values
        return self.fc(self.dropout(torch.cat([mean_pool, max_pool], dim=1)))


def load_checkpoint(model_path: Path, device: torch.device) -> dict:
    """Load weights, training config and label names."""
    try:
        return torch.load(model_path, map_location=device, weights_only=True)
    except (OSError, RuntimeError, pickle.UnpicklingError) as exc:
        logger.error("action=ml.load_model status=failed reason=%s", type(exc).__name__)
        raise ModelUnavailableError() from exc


def load_vocab(vocab_path: Path) -> dict[str, int]:
    """Map each word to its row in the embedding matrix."""
    try:
        words = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("action=ml.load_vocab status=failed reason=%s", type(exc).__name__)
        raise ModelUnavailableError() from exc
    return {word: index for index, word in enumerate(words)}


class ClaimClassifier:
    """A saved claim filter that returns class probabilities for raw sentences."""

    def __init__(self, model_path: Path, vocab_path: Path, device: torch.device) -> None:
        checkpoint = load_checkpoint(model_path, device)
        self.config = checkpoint["config"]
        self.label_names = checkpoint["label_names"]
        self.stoi = load_vocab(vocab_path)
        self.device = device
        self.model = BiLSTMClassifier(
            len(self.stoi),
            self.config["embed_dim"],
            self.config["hidden_dim"],
            self.config["num_layers"],
            self.config["dropout"],
        ).to(device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def encode(self, text: str) -> list[int]:
        ids = [self.stoi.get(token, UNK_ID) for token in tokenize(text)][: self.config["max_len"]]
        return ids or [UNK_ID]

    @torch.no_grad()
    def predict_proba(self, texts: Sequence[str], batch_size: int = 256) -> torch.Tensor:
        """Return a [n_texts, n_classes] tensor of probabilities."""
        probs = []
        for start in range(0, len(texts), batch_size):
            batch = [torch.tensor(self.encode(text)) for text in texts[start:start + batch_size]]
            lengths = torch.tensor([len(ids) for ids in batch])
            x = pad_sequence(batch, batch_first=True, padding_value=PAD_ID).to(self.device)
            probs.append(torch.softmax(self.model(x, lengths), dim=1).cpu())
        return torch.cat(probs)
