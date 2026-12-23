"""Check that concatenated ground truth lines up with the videos it labels.

GT arrays here store every test video back to back, `n_snippets * 16` frames each,
in test-list order. Nothing in the array marks where a video starts, so a wrong
length or order shifts labels between videos without raising an error. These
checks compare the array with facts it cannot fake: its total length, the normal
videos, and the annotated intervals.
"""

import os
import re
from collections import defaultdict

import numpy as np

from eval.patch_metrics import load_bbox_annotations


TOLERANCE = 16  # frames; one snippet, covers rounding and 0- vs 1-based frame numbers

# Files with trustworthy temporal intervals. MSAD_Annotation.txt has frame counts only.
INTERVAL_FILES = {
    "ucf": "list/UCF_Annotation.txt",
    "xdviolence": "list/XD_Annotation.txt",
}


class GTAlignmentError(ValueError):
    """Ground truth does not line up with the evaluated videos."""


def video_key(name):
    """Video id without folder, extension or codec suffix. XD names contain dots."""
    name = re.sub(r"\.(mp4|npy)$", "", str(name).split("/")[-1])
    return re.sub(r"_x264$", "", name)


def load_temporal_intervals(dataset, root="."):
    """{video key: [(start, end), ...]} for a dataset, or {} if it has no interval file."""
    if dataset not in INTERVAL_FILES:
        return {}
    first = 3 if dataset == "ucf" else 1  # UCF: path count class s e s e; XD: name s e ...
    out = {}
    with open(os.path.join(root, INTERVAL_FILES[dataset])) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            edges = [int(x) for x in parts[first:]]
            intervals = [(s, e) for s, e in zip(edges[::2], edges[1::2]) if s >= 0]
            if intervals:
                out[video_key(parts[0])] = intervals
    return out


def intervals_from_bbox_index(ann_index):
    """{video key: [(start, end), ...]} from patch_metrics.load_bbox_annotations()."""
    out = defaultdict(list)
    for file_name, entries in ann_index.items():
        for entry in entries:
            for box in entry.get("bounding_boxes", []):
                out[video_key(file_name)].append((int(box["start_frame"]), int(box["end_frame"])))
    return dict(out)


def _describe(items, limit=5):
    more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more


def check_gt_alignment(
    gt,
    video_names,
    frames_count_per_video,
    is_normal,
    intervals=None,
    require_coverage=True,
    tolerance=TOLERANCE,
):
    """
    Raise GTAlignmentError unless per-frame GT matches the videos, in this order.

    gt               : frame labels, or (n_frames, patches) labels; a frame counts as
                       anomalous if any of its patches is
    is_normal        : one bool per video
    intervals        : {video key: [(start, end), ...]}; videos without an entry only
                       get the length and normal-video checks
    require_coverage : also require labels inside every interval. Turn off for patch
                       GT, where a small box may activate no patch.

    Returns the number of videos whose labels were compared with intervals.
    """
    anomalous = np.asarray(gt) > 0
    if anomalous.ndim == 2:
        anomalous = anomalous.any(axis=1)
    counts = [int(c) for c in frames_count_per_video]
    if not len(counts) == len(video_names) == len(is_normal):
        raise GTAlignmentError(
            f"{len(video_names)} names, {len(counts)} lengths and {len(is_normal)} "
            "normal flags do not describe the same videos"
        )
    if sum(counts) != len(anomalous):
        raise GTAlignmentError(
            f"video lengths sum to {sum(counts)} frames but the GT has {len(anomalous)}"
        )

    intervals = intervals or {}
    normals, disagree, compared, start_of_video = [], [], 0, 0
    for name, n, normal in zip(video_names, counts, is_normal):
        y = anomalous[start_of_video:start_of_video + n]
        start_of_video += n
        if normal:
            if y.any():
                normals.append(f"{name} ({int(y.sum())} frames)")
            continue
        spans = intervals.get(video_key(name))
        if not spans:
            continue
        compared += 1
        allowed = np.zeros(n, dtype=bool)
        required = np.zeros(n, dtype=bool)
        for s, e in spans:
            allowed[max(s - tolerance, 0):e + tolerance + 1] = True
            required[s + tolerance:max(e - tolerance + 1, 0)] = True
        bad = (y & ~allowed).any()
        if require_coverage:
            visible = any(s + tolerance < n for s, _ in spans)
            bad = bad or (required & ~y).any() or (visible and not y.any())
        if bad:
            disagree.append(str(name))

    problems = []
    if normals:
        problems.append(f"{len(normals)} normal videos have anomalous frames: {_describe(normals)}")
    if disagree:
        problems.append(
            f"{len(disagree)} videos disagree with their annotated intervals: {_describe(disagree)}"
        )
    if problems:
        raise GTAlignmentError("GT is misaligned: " + "; ".join(problems))
    return compared


def is_normal_name(name):
    """Normal test videos by file name: UCF 'Normal_', MSAD 'MSAD_normal_', XD 'label_A'."""
    name = str(name)
    return "normal" in name.lower() or name.endswith("label_A")


def load_reference_boxes(path, default_path):
    """
    Box annotations to compare patch GT with: the given file, else the dataset default.

    `--bbox_annotations ''` must work without any box file, so a missing default only
    skips the interval comparison. A missing file that was asked for is an error.
    """
    if not path and not os.path.exists(default_path):
        print(f"Note: {default_path} not found; patch GT is not compared with annotated intervals")
        return {}
    return load_bbox_annotations(path or default_path)


def check_patch_gt_alignment(patch_gt, patches_per_frame, video_names,
                             frames_count_per_video, ann_index):
    """check_gt_alignment for flat patch GT, against the boxes it was built from."""
    patch_gt = np.asarray(patch_gt)
    if patch_gt.size % patches_per_frame:
        raise GTAlignmentError(
            f"patch GT length {patch_gt.size} is not a multiple of {patches_per_frame}"
        )
    return check_gt_alignment(
        patch_gt.reshape(-1, patches_per_frame),
        video_names,
        frames_count_per_video,
        [is_normal_name(n) for n in video_names],
        intervals=intervals_from_bbox_index(ann_index),
        require_coverage=False,
    )
