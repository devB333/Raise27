import numpy as np
import pytest
import torch

from halluprobe.metrics import auprc, auroc, choose_threshold, confusion_metrics, ece
from halluprobe.probe import Probe, load_checkpoint, save_checkpoint, train_probe


def toy_data(n=200, dim=8, seed=0):
    """Two well-separated Gaussian blobs with awkward feature scales."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    x = rng.normal(size=(n, dim)) + 4.0 * y[:, None]
    x = x * np.logspace(-2, 3, dim) + 50.0  # the probe must standardize to cope with this
    return x.astype(np.float32), y


@pytest.mark.parametrize("arch", ["linear", "mlp"])
def test_probe_overfits_separable_toy_set(cfg, arch):
    x, y = toy_data()
    probe, info = train_probe(x, y, x, y, dict(cfg["probe"], arch=arch), seed=0)
    scores = probe.predict_proba(x)
    assert auroc(y, scores) == 1.0
    assert confusion_metrics(y, scores, info["threshold"])["accuracy"] == 1.0
    assert info["val_auroc"] == 1.0


def test_standardization_uses_training_statistics(cfg):
    x, y = toy_data()
    probe, _ = train_probe(x, y, x[:20], y[:20], cfg["probe"], seed=0)
    np.testing.assert_allclose(probe.mean.numpy(), x.mean(axis=0), rtol=1e-4)
    np.testing.assert_allclose(probe.std.numpy(), x.std(axis=0, ddof=1), rtol=1e-4)


def test_training_is_deterministic_for_a_seed(cfg):
    x, y = toy_data()
    first, _ = train_probe(x, y, x, y, cfg["probe"], seed=3)
    second, _ = train_probe(x, y, x, y, cfg["probe"], seed=3)
    for a, b in zip(first.state_dict().values(), second.state_dict().values()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("arch", ["linear", "mlp"])
def test_checkpoint_round_trip(cfg, tmp_path, arch):
    x, y = toy_data()
    probe, info = train_probe(x, y, x, y, dict(cfg["probe"], arch=arch, dropout=0.2), seed=0)
    meta = {"layer": 2, "pooling": "mean", "threshold": info["threshold"], "model_name": "tiny", "num_hidden_layers": 3}
    path = save_checkpoint(tmp_path / "ckpt" / "probe.pt", probe, meta)

    loaded, loaded_meta = load_checkpoint(path)
    assert loaded_meta == meta
    assert (loaded.arch, loaded.input_dim, loaded.hidden_sizes, loaded.dropout) == (
        probe.arch,
        probe.input_dim,
        probe.hidden_sizes,
        probe.dropout,
    )
    for key, value in probe.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    assert not torch.equal(loaded.mean, torch.zeros_like(loaded.mean))  # statistics travelled with the weights
    np.testing.assert_array_equal(loaded.predict_proba(x), probe.predict_proba(x))


def test_bad_architecture_is_rejected():
    with pytest.raises(ValueError):
        Probe(8, "transformer")
    with pytest.raises(ValueError):
        Probe(8, "mlp", hidden_sizes=[4, 4, 4])


def test_metrics_on_known_values():
    y = [0, 0, 1, 1]
    assert auroc(y, [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert auprc(y, [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.8333333)
    assert auroc(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)  # ties count half
    assert auroc([0, 1], [0.9, 0.1]) == 0.0
    assert auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0 and auprc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    m = confusion_metrics(y, [0.1, 0.6, 0.4, 0.9], threshold=0.5)
    assert m["accuracy"] == 0.5 and m["f1"] == pytest.approx(0.5)
    # Perfectly calibrated bins give zero ECE; confidently wrong predictions give a large one.
    assert ece([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.0)
    assert ece([0, 0], [0.95, 0.95]) == pytest.approx(0.95)


def test_threshold_separates_validation_scores():
    y = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.3, 0.6, 0.7, 0.8]
    for metric in ("youden", "f1", "accuracy"):
        threshold = choose_threshold(y, scores, metric)
        assert 0.3 < threshold <= 0.6
        assert confusion_metrics(y, scores, threshold)["accuracy"] == 1.0


def test_shuffled_label_control_permutes_labels_by_seed(cfg, model, tokenizer, records, monkeypatch):
    """The control must train on permuted labels, differently for each seed, and leave the real fit alone."""
    from halluprobe import experiments
    from halluprobe.activations import extract_split

    extract_split(cfg, model, tokenizer, records, "train", log=lambda *_: None)
    extract_split(cfg, model, tokenizer, records[:8], "val", log=lambda *_: None)
    seen = []

    def record_labels(x_train, y_train, x_val, y_val, *args, **kwargs):
        seen.append((y_train.copy(), y_val.copy()))
        raise StopIteration

    monkeypatch.setattr(experiments, "train_probe", record_labels)
    for seed in (None, 0, 1):
        try:
            experiments.fit_probe(cfg, 2, "last", shuffle_seed=seed)
        except StopIteration:
            pass
    true_train = np.array([r["label"] for r in records])
    assert np.array_equal(seen[0][0], true_train)
    for y_train, y_val in seen[1:]:
        assert sorted(y_train) == sorted(true_train) and not np.array_equal(y_train, true_train)
        assert sorted(y_val) == sorted(r["label"] for r in records[:8])
    assert not np.array_equal(seen[1][0], seen[2][0])
