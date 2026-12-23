"""Mean and std over seeds."""

import pytest

from eval.aggregate_seeds import aggregate, format_table


def result(auc, chance, youden, tiou, **extra):
    leaf = {"mean": 0.2, "std": 0.01}
    return dict({
        "spatial_pauc": auc, "optimal_patch_threshold": youden, "iou_mode": "bbox",
        "tiou": {f"{youden:.6g}": tiou, "0.5": 0.3},
        "random": {"n_draws": 20, "spatial_pauc": {"mean": chance, "std": 0.01},
                   "tiou": {f"{youden:.6g}": leaf, "0.5": leaf}},
    }, **extra)


def test_mean_std_and_margin():
    out = aggregate([result(0.56, 0.50, 0.41, 0.20), result(0.58, 0.50, 0.42, 0.25),
                     result(0.60, 0.53, 0.43, 0.30)])
    auc = out["spatial_pauc"]
    assert auc["mean"] == pytest.approx(0.58)
    assert auc["std"] == pytest.approx(0.02)            # sample std, n - 1
    assert auc["random_mean"] == pytest.approx(0.51)
    assert auc["margin"]["mean"] == pytest.approx(0.07)
    # Youden thresholds differ per seed but describe the same readout.
    assert out["tiou/youden"]["values"] == [0.20, 0.25, 0.30]
    assert set(out) == {"spatial_pauc", "tiou/0.5", "tiou/youden"}


def test_single_seed_has_no_std():
    out = aggregate([result(0.56, 0.50, 0.41, 0.20)])
    assert out["spatial_pauc"]["std"] is None
    assert "n/a" in format_table(out)


def test_results_without_baseline():
    results = [result(0.56, 0.50, 0.41, 0.20), result(0.58, 0.50, 0.42, 0.25)]
    results[1].pop("random")
    assert "margin" not in aggregate(results)["spatial_pauc"]


def test_different_protocols_are_refused():
    with pytest.raises(ValueError, match="iou_mode"):
        aggregate([result(0.56, 0.5, 0.41, 0.2), result(0.58, 0.5, 0.42, 0.2, iou_mode="patch")])
