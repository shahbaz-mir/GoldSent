import numpy as np
import pytest

torch = pytest.importorskip("torch")

from goldsent.config import load_config  # noqa: E402
from goldsent.data.synthetic import make_synthetic_raw  # noqa: E402
from goldsent.evaluation.walk_forward import walk_forward_splits  # noqa: E402
from goldsent.features.build import build_features  # noqa: E402
from goldsent.models.base import prepare_fold  # noqa: E402
from goldsent.models.neural import GoldSentNet, NeuralModel  # noqa: E402


@pytest.fixture(scope="module")
def fold():
    cfg = load_config()
    fs = build_features(make_synthetic_raw("2016-01-01", "2021-12-31"), cfg)
    f = walk_forward_splits(fs.X.index, 1, initial_train_years=4)[0]
    return prepare_fold(fs.X, fs.targets["y_mcx_1"], fs.groups, list(fs.groups),
                        f.train, f.val, f.test, seq_len=10, past_return=fs.X["mcx_ret"])


def test_sequences_end_at_row(fold):
    rows = fold.test[:3]
    seq = fold.sequences(rows)
    assert seq.shape == (3, 10, fold.X.shape[1])
    np.testing.assert_array_equal(seq[:, -1], fold.X[rows])
    np.testing.assert_array_equal(seq[:, 0], fold.X[rows - 9])


def test_scaler_fitted_on_train_only(fold):
    assert np.allclose(fold.X[fold.train].mean(0), 0, atol=0.15)


def test_goldsent_forward_shapes():
    net = GoldSentNet([3, 2, 4], group_dim=8, hidden=16, dropout=0.0)
    net.set_slices([np.arange(0, 3), np.arange(3, 5), np.arange(5, 9)])
    logit, alpha = net(torch.randn(5, 7, 9))
    assert logit.shape == (5,) and alpha.shape == (5, 3)
    assert torch.allclose(alpha.sum(1), torch.ones(5))


@pytest.mark.parametrize("arch", ["lstm", "lstm_attention", "goldsent"])
def test_neural_models_train_and_beat_chance(fold, arch):
    m = NeuralModel(arch, hidden_size=16, group_dim=8, max_epochs=15, min_epochs=5, patience=4).fit(fold)
    p = m.predict_proba(fold, fold.test)
    assert p.shape == (len(fold.test),) and ((p >= 0) & (p <= 1)).all()
    acc = ((p >= 0.5) == fold.y[fold.test]).mean()
    assert acc > 0.55
    att = m.explain(fold, fold.test)
    if arch == "goldsent":
        assert list(att.columns) == [g for g, _ in fold.group_slices]
    else:
        assert att is None
