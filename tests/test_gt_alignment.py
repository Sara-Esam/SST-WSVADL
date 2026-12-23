import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from eval.gt_alignment import (
    GTAlignmentError,
    check_gt_alignment,
    check_patch_gt_alignment,
    load_reference_boxes,
    load_temporal_intervals,
    video_key,
)
from eval.patch_metrics import load_bbox_annotations, load_patch_gt

ROOT = Path(__file__).resolve().parents[1]
PATCHES = 64
BOXES = "annotations/merged_ucf_crime_0.25_quantized.json"


def ucf_videos():
    """(name, raw frame count) in the order of the GT arrays."""
    with open(ROOT / "list/UCF_Annotation.txt") as f:
        rows = [line.split() for line in f if line.strip()]
    return [video_key(r[0]) for r in rows], [int(r[1]) for r in rows]


def whole_snippets(counts):
    return [c // 16 * 16 for c in counts]


def ucf_frame_gt():
    names, counts = ucf_videos()
    counts = whole_snippets(counts)
    intervals = load_temporal_intervals("ucf", ROOT)
    parts = []
    for name, n in zip(names, counts):
        y = np.zeros(n)
        for s, e in intervals.get(name, []):
            y[s:e + 1] = 1
        parts.append(y)
    return np.concatenate(parts), names, counts, ["Normal" in n for n in names], intervals


def test_annotation_and_test_list_have_the_same_order():
    with open(ROOT / "list/UCF_Test.list") as f:
        assert [video_key(line.split()[0]) for line in f if line.strip()] == ucf_videos()[0]


@pytest.mark.parametrize("gt, boxes", [
    ("frame_label/ucf_gt_patches_0.25.npz", BOXES),
    ("frame_label/ucf_gt_patches_0.5.npz", BOXES),
    ("frame_label/noletterbox/ucf_gt_patches_0.25.npz",
     "annotations/noletterbox/merged_ucf_crime_0.25_quantized.json"),
])
def test_shipped_patch_gt_is_aligned(gt, boxes):
    names, counts = ucf_videos()
    patch_gt = load_patch_gt(str(ROOT / gt))
    assert patch_gt.size == 1_109_824 * PATCHES
    index = load_bbox_annotations(ROOT / boxes)
    assert check_patch_gt_alignment(patch_gt, PATCHES, names, whole_snippets(counts), index) == 140
    with pytest.raises(GTAlignmentError, match="sum to 1111808 frames but the GT has 1109824"):
        check_patch_gt_alignment(patch_gt, PATCHES, names, counts, index)


def test_raw_pointer_drift_is_caught_even_when_lengths_agree():
    """The bug seen elsewhere: raw frame counts used on whole-snippet GT."""
    gt, names, _, normal, intervals = ucf_frame_gt()
    raw = ucf_videos()[1]
    padded = np.concatenate([gt, np.zeros(sum(raw) - len(gt))])
    with pytest.raises(GTAlignmentError, match="37 normal videos have anomalous frames"):
        check_gt_alignment(padded, names, raw, normal, intervals)


def test_frame_gt_checks():
    gt, names, counts, normal, intervals = ucf_frame_gt()
    assert check_gt_alignment(gt, names, counts, normal, intervals) == 140
    # 0- versus 1-based frame numbers move labels by one frame inside each video
    ends = np.cumsum(counts)[:-1]
    one_based = np.concatenate([np.append(y[1:], y[-1:]) for y in np.split(gt, ends)])
    assert check_gt_alignment(one_based, names, counts, normal, intervals) == 140
    with pytest.raises(GTAlignmentError, match="intervals"):
        check_gt_alignment(np.roll(gt, 40), names, counts, normal, intervals)
    with pytest.raises(GTAlignmentError, match="intervals"):
        check_gt_alignment(np.zeros_like(gt), names, counts, normal, intervals)
    order = [1, 0] + list(range(2, len(names)))
    with pytest.raises(GTAlignmentError):
        check_gt_alignment(gt, *([x[i] for i in order] for x in (names, counts, normal)), intervals)


def test_normal_check_works_without_intervals():
    with pytest.raises(GTAlignmentError, match="normal"):
        check_gt_alignment([0, 1, 0, 1], ["a", "b"], [2, 2], [False, True])


def test_reference_boxes_are_optional_only_when_not_requested(tmp_path):
    missing = str(tmp_path / "missing.json")
    assert load_reference_boxes("", missing) == {}
    assert load_reference_boxes("", str(ROOT / BOXES))
    with pytest.raises(FileNotFoundError):
        load_reference_boxes(missing, str(ROOT / BOXES))


def test_xd_names_with_dots_match_their_intervals():
    intervals = load_temporal_intervals("xdviolence", ROOT)
    with open(ROOT / "list/XD_Test.list") as f:
        keys = [video_key(line.strip()) for line in f if line.strip()]
    assert keys and all(k in intervals for k in keys)


@pytest.mark.parametrize("folder", ["frame_label", "frame_label/noletterbox"])
def test_liu_ma_labels_match_their_frame_lists(folder):
    for gt_path in (ROOT / folder).glob("Liu_Ma_Test_gt_*.pkl"):
        frames_path = str(gt_path).replace("_gt_", "_subset_frames_")
        gt, frames = (pickle.load(open(p, "rb")) for p in (gt_path, frames_path))
        assert all(len(gt[k]) == len(v) * PATCHES for k, v in frames.items() if k in gt)


@pytest.fixture
def generic_eval(tmp_path):
    """Two short videos evaluated through the real command line."""
    names, counts = ["Arson001", "Normal_Videos_001"], [96, 64]
    gt = np.zeros((160, PATCHES), dtype=np.int64)
    gt[40:71, :4] = 1
    corners = [[0, 0], [160, 0], [160, 30], [0, 30]]
    (tmp_path / "boxes.json").write_text(json.dumps([{
        "id": 0, "file_name": "Arson001_x264.mp4", "start_frame": 40, "end_frame": 70,
        "bounding_boxes": [{"id": 0, "start_frame": 40, "end_frame": 70,
                            "keyframes": {"40": corners, "70": corners}}],
    }]))
    rng = np.random.default_rng(0)
    (tmp_path / "scores.json").write_text(json.dumps({
        "video_names": names, "frames_count_per_video": counts, "optimal_threshold": 0.5,
        "frame_scores": [rng.random(c).tolist() for c in counts],
    }))
    np.save(tmp_path / "preds.npy", rng.random(gt.size))

    def run(labels):
        np.save(tmp_path / "gt.npy", labels.ravel())
        return subprocess.run(
            [sys.executable, "eval/patch_evaluation_generic.py", "--grid_h", "8", "--grid_w", "8",
             "--patch_preds", str(tmp_path / "preds.npy"),
             "--frame_scores", str(tmp_path / "scores.json"),
             "--patch_gt", str(tmp_path / "gt.npy"),
             "--bbox_annotations", str(tmp_path / "boxes.json")],
            cwd=ROOT, capture_output=True, text=True)

    return gt, run


def test_generic_evaluation_accepts_aligned_and_rejects_shifted_gt(generic_eval):
    gt, run = generic_eval
    ok = run(gt)
    assert ok.returncode == 0, ok.stderr
    assert "PAUC" in ok.stdout
    shifted = run(np.roll(gt, 60, axis=0))
    assert shifted.returncode != 0 and "GTAlignmentError" in shifted.stderr
    too_long = run(np.concatenate([gt, gt[:16]]))
    assert "sum to 160 frames but the GT has 176" in too_long.stderr
