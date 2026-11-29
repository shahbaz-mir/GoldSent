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


def test_group_dropout_hides_groups_only_in_training():
    net = GoldSentNet([2, 2, 2], group_dim=4, hidden=8, dropout=0.0, group_dropout=0.9)
    net.set_slices([np.arange(0, 2), np.arange(2, 4), np.arange(4, 6)])
    x = torch.randn(64, 5, 6)
    net.train()
    _, alpha = net(x)
    assert (alpha == 0).any()                       # some groups hidden
    assert torch.allclose(alpha.sum(1), torch.ones(64))  # at least one group always kept
    net.eval()
    _, alpha = net(x)
    assert (alpha > 0).all()


def test_search_and_seed_ensemble(fold):
    m = NeuralModel("goldsent", max_epochs=4, min_epochs=1, patience=2, n_seeds=2,
                    search=[{"hidden_size": 8, "group_dim": 4}, {"hidden_size": 16}]).fit(fold)
    assert len(m.nets) == 2 and len(m.search_scores) == 2
    assert m.chosen in [{**m.base, "hidden_size": 8, "group_dim": 4}, {**m.base, "hidden_size": 16}]


def test_goldsent_attention_discriminates_between_groups(fold):
    """On synthetic data where price and cross-market groups carry the signal, attention is not uniform."""
    m = NeuralModel("goldsent", n_seeds=1, max_epochs=30, min_epochs=5, patience=6).fit(fold)
    att = m.explain(fold, fold.test).mean()
    assert att.max() > 2.0 / len(att)
    assert m.nets[0].last_entropy is not None
