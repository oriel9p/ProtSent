import numpy as np
import pytest
import transformers
from sklearn.metrics import roc_auc_score

if not hasattr(transformers, "EsmcForMaskedLM"):
    pytest.skip("The campaign uses its native ESM-C runtime", allow_module_level=True)

from campaign import foundation_transfer as transfer


def test_selected_whitening_reuses_train_features_and_preserves_primary_predictions(
    tmp_path, monkeypatch
):
    fit = np.array(
        [[-2.0, -0.1], [-1.5, 1.0], [-0.9, 1.9], [0.0, 3.1], [1.0, 4.8], [2.0, 5.0]]
    )
    held_out = np.array([[7.0, 2.0], [-8.0, 16.0], [-1.0, -3.0], [3.0, 8.0]])
    train = [(f"train-{i}", i % 2) for i in range(len(fit))]
    test = [(f"test-{i}", i % 2) for i in range(len(held_out))]
    calls = []

    def embed(model, rows, batch_size):
        calls.append((model, rows is train))
        return {
            "features": fit if rows is train else held_out,
            "sequence_sha256": np.array([seq for seq, _ in rows]),
            "labels": np.array([label for _, label in rows]),
        }

    monkeypatch.setattr(transfer, "embed_in_order", embed)
    report = transfer.evaluate(
        [("selected", "selected"), ("vanilla", "vanilla")],
        {"transfer": (train, test)},
        tmp_path,
        2,
    )["transfer"]
    assert calls == [
        ("selected", True),
        ("selected", False),
        ("vanilla", True),
        ("vanilla", False),
    ]
    secondary = report["selected_whitening"]
    assert secondary["raw"] == report["encoders"]["selected"]
    assert secondary["fit"]["proteins"] == len(fit)
    with (
        np.load(tmp_path / "transfer_predictions.npz") as primary,
        np.load(tmp_path / secondary["predictions_and_transform"]) as white,
    ):
        assert set(primary.files) == {
            "labels",
            "sequence_sha256",
            "class_order",
            "selected_prediction",
            "selected_probabilities",
            "vanilla_prediction",
            "vanilla_probabilities",
        }
        np.testing.assert_allclose(white["mean"], fit.mean(axis=0, keepdims=True))
        matrix = white["matrix"]
        np.testing.assert_allclose(
            matrix.T @ np.cov(fit, rowvar=False) @ matrix,
            np.eye(fit.shape[1]),
            atol=1e-12,
        )
        labels = primary["labels"]
        raw_auc = roc_auc_score(labels, primary["selected_probabilities"][:, 1])
        white_auc = roc_auc_score(labels, white["probabilities"][:, 1])
        gain = np.mean(white["prediction"] == labels) - np.mean(
            primary["selected_prediction"] == labels
        )
        assert secondary["whitened_minus_raw"]["AUC"][0] == pytest.approx(
            white_auc - raw_auc
        )
        assert secondary["whitened_minus_raw"]["Accuracy"][0] == pytest.approx(gain)
