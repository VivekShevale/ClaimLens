from pathlib import Path

import pytest
import torch

from app.enums import ClaimLabel
from app.exceptions import ModelUnavailableError
from app.ml import BiLSTMClassifier, ClaimClassifier
from app.paths import FINAL_MODEL, FINAL_VOCAB


def test_forward_shape_and_padding_independence() -> None:
    torch.manual_seed(0)
    model = BiLSTMClassifier(vocab_size=50, embed_dim=8, hidden_dim=6, num_layers=2, dropout=0.1).eval()
    x = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 0, 0, 0]])
    lengths = torch.tensor([3, 2])
    out = model(x, lengths)
    assert out.shape == (2, 3)

    # Extra padding must not change the result.
    x_more_padding = torch.cat([x, torch.zeros(2, 4, dtype=torch.long)], dim=1)
    assert torch.allclose(out, model(x_more_padding, lengths), atol=1e-6)


@pytest.mark.skipif(not FINAL_MODEL.exists(), reason="final model not trained or downloaded")
def test_final_model_predicts_probabilities() -> None:
    clf = ClaimClassifier(FINAL_MODEL, FINAL_VOCAB, torch.device("cpu"))
    probs = clf.predict_proba(["Unemployment has doubled since 2019.", "Thank you all for coming tonight."])
    assert probs.shape == (2, 3)
    assert torch.allclose(probs.sum(1), torch.ones(2), atol=1e-5)
    check_worthy = clf.label_names.index(ClaimLabel.CHECK_WORTHY.value)
    assert probs[0, check_worthy] > probs[1, check_worthy]


def test_missing_model_raises_model_unavailable(tmp_path: Path) -> None:
    with pytest.raises(ModelUnavailableError):
        ClaimClassifier(tmp_path / "missing.pt", tmp_path / "missing.json", torch.device("cpu"))
