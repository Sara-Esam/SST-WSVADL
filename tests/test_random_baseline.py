"""The random-patch baseline, and the vectorized IoU it relies on."""

import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from eval.patch_metrics import (
    compute_bbox_iou,
    compute_tiou,
    evaluate_patch_localization,
    frame_ious,
    patches_to_bbox,
    random_patch_baseline,
    save_patch_gt,
    shuffle_patches,
)


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 64
NAMES = ["Arson001", "Abuse002", "Normal_Videos_003", "Fighting004"] + [f"Assault{i:03d}" for i in range(30)]
COUNTS = [32] * len(NAMES)


def make_case(quality, seed=0):
    """
    Videos with one GT box in their middle frames. quality=0 gives maps unrelated to
    the GT, larger values add that much score to the GT patches.
    """
    rng = np.random.default_rng(seed)
    scores, gts, temporal = [], [], []
    for name, n in zip(NAMES, COUNTS):
        grid = np.zeros((8, 8), dtype=np.int64)
        y, x = rng.integers(0, 5, 2)
        grid[y:y + 3, x:x + 3] = 1
        gt = np.zeros((n, P), dtype=np.int64)
        if "Normal" not in name:
            gt[8:24] = grid.ravel()
        scores.append(rng.random(P) + quality * gt.max(axis=0) + np.zeros((n, 1)))
        gts.append(gt)
        temporal.append(rng.random(n) * 0.3 + 0.5 * (gt.sum(axis=1) > 0))
    return (np.concatenate(scores).ravel(), np.concatenate(temporal), np.concatenate(gts).ravel(),
            COUNTS, NAMES)


def test_frame_ious_match_scalar_version():
    rng = np.random.default_rng(0)
    preds = (rng.random((300, P)) < rng.random((300, 1)) * 0.2).astype(float)
    gts = (rng.random((300, P)) < rng.random((300, 1)) * 0.2).astype(float)
    preds[:5] = 0
    gts[3:10] = 0
    json_boxes = [None if i % 7 == 0 else [*(rng.random(2) * 60), *(65 + rng.random(2) * 60)]
                  for i in range(300)]

    from_gt = [-1.0 if g.sum() == 0 else compute_bbox_iou(patches_to_bbox(p), patches_to_bbox(g))
               for p, g in zip(preds, gts)]
    from_json = [-1.0 if b is None else compute_bbox_iou(patches_to_bbox(p), b)
                 for p, b in zip(preds, json_boxes)]
    patch = [-1.0 if g.sum() == 0 else np.sum(p * g) / (np.sum(p + g - p * g) + 1e-6)
             for p, g in zip(preds, gts)]
    assert frame_ious(preds, gts).tolist() == from_gt
    assert frame_ious(preds, gts, gt_bboxes_frame=json_boxes).tolist() == from_json
    assert frame_ious(preds, gts, mode="patch").tolist() == patch


def test_shuffle_keeps_scores_and_uses_one_permutation_per_video():
    scores = np.random.default_rng(0).random((6, P))
    scores[1:3] = scores[0]
    out = shuffle_patches(scores, ["a", "a", "a", "b", "b", "a"], np.random.default_rng(1))
    assert np.array_equal(np.sort(out, axis=1), np.sort(scores, axis=1))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[0], out[2])
    order_a, order_b = np.argsort(out[0]), np.argsort(out[3])
    assert not np.array_equal(np.argsort(scores[0])[order_a], np.argsort(scores[3])[order_b])


@pytest.mark.parametrize("iou_mode", ["bbox", "patch"])
def test_uninformative_maps_score_at_chance_and_good_maps_above(iou_mode):
    def compare(quality):
        case = make_case(quality)
        res = evaluate_patch_localization(*case, temporal_threshold=0.4, patches_per_frame=P,
                                          patch_thresholds=(0.9,), iou_mode=iou_mode)
        rand = res["random"]
        return ((res["spatial_pauc"], rand["spatial_pauc"]), (res["tiou"][0.9], rand["tiou"][0.9]))

    for value, chance in compare(quality=0.0):
        assert abs(value - chance["mean"]) < 4 * chance["std"]
    for value, chance in compare(quality=1.0):
        assert value > chance["mean"] + 10 * chance["std"]
    assert abs(compare(0.0)[0][1]["mean"] - 0.5) < 0.02


def test_baseline_uses_the_same_protocol_as_the_metric():
    """A constant map is its own shuffle, so its baseline must equal its TIoU with no spread."""
    _, temporal, gt, counts, names = make_case(0.0)
    flat = np.ones(len(gt))
    for anomaly_only in (False, True):
        tiou, _ = compute_tiou(flat, temporal, gt, counts, names, temporal_threshold=0.4,
                               anomaly_frames_only=anomaly_only)
        rand = random_patch_baseline(flat, temporal, gt, counts, names, 0.4, P, (0.5,), n_draws=3,
                                     anomaly_frames_only=anomaly_only)
        assert rand["tiou"][0.5]["mean"] == pytest.approx(tiou)
        assert rand["tiou"][0.5]["std"] == pytest.approx(0)
        assert rand["spatial_pauc"]["mean"] == 0.5


def test_baseline_is_optional_and_reproducible():
    case = make_case(0.0)
    kwargs = dict(temporal_threshold=0.4, patches_per_frame=P)
    without = evaluate_patch_localization(*case, random_draws=0, **kwargs)
    first = evaluate_patch_localization(*case, random_draws=3, **kwargs)
    second = evaluate_patch_localization(*case, random_draws=3, **kwargs)
    assert "random" not in without
    assert first == second
    first.pop("random")
    assert first == without
    with pytest.raises(ValueError):
        evaluate_patch_localization(*case, random_draws=1, **kwargs)


def test_command_lines(tmp_path):
    """Both cached-score entry points write the baseline, and the outputs aggregate over seeds."""
    def run(script, *args):
        subprocess.run([sys.executable, os.path.join(REPO, "eval", script), *map(str, args)],
                       check=True, cwd=str(tmp_path))

    _, temporal, gt, counts, names = make_case(0.0)
    per_video = np.split(temporal, np.cumsum(counts)[:-1])
    with open(tmp_path / "frames.json", "w") as f:
        json.dump({"video_names": names, "frames_count_per_video": counts, "optimal_threshold": 0.4,
                   "frame_scores": [v.tolist() for v in per_video]}, f)
    save_patch_gt(str(tmp_path / "gt.npz"), gt)
    maps = gt.reshape(-1, 32, P)
    anomalous = [i for i, n in enumerate(names) if "Normal" not in n]
    with open(tmp_path / "Liu_Ma_Test_subset_frames_0.25.pkl", "wb") as f:
        pickle.dump({f"{names[i]}_x264": ["10", "20"] for i in anomalous}, f)
    with open(tmp_path / "Liu_Ma_Test_gt_0.25.pkl", "wb") as f:
        pickle.dump({f"{names[i]}_x264": maps[i, [9, 19]].ravel() for i in anomalous}, f)

    for seed in (0, 1, 2):
        np.save(tmp_path / "preds.npy", make_case(0.0, seed)[0])
        common = ("--patch_preds", "preds.npy", "--frame_scores", "frames.json", "--random_draws", 5)
        run("patch_evaluation_generic.py", *common, "--patch_gt", "gt.npz", "--grid_h", 8, "--grid_w", 8,
            "--bbox_annotations", "", "--output", f"generic_{seed}.json")
        run("patch_evaluation_liu_ma.py", *common, "--liu_ma_dir", ".", "--topk", 10,
            "--output", f"liu_ma_{seed}.json")

    for stage, metrics in (("generic", ("spatial_pauc", "tiou/0.5", "tiou/youden")),
                           ("liu_ma", ("spatial_auc_sub", "tiou/bbox/topk/10", "tiou/patch/threshold/youden"))):
        run("aggregate_seeds.py", "--results", *(f"{stage}_{s}.json" for s in (0, 1, 2)),
            "--output", f"{stage}.json")
        with open(tmp_path / f"{stage}.json") as f:
            summary = json.load(f)
        assert summary["n_seeds"] == 3
        for m in metrics:
            assert {"mean", "std", "random_mean", "margin"} <= set(summary["metrics"][m])
