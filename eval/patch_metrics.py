"""Patch-level localization metrics (PAUC, PAP, TIoU).

Paper numbers use bounding-box TIoU: thresholded patch maps are converted to a
tight bbox per frame, then IoU is taken against the GT bbox and gated by the
temporal score.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score


DEFAULT_BBOX_ANNOTATIONS = {
    "ucf": "annotations/merged_ucf_crime_0.25_quantized.json",
    "msad": "annotations/merged_MSAD_0.25_quantized.json",
    "xdviolence": "annotations/merged_xd-v_0.25_quantized.json",
}

DEFAULT_VIDEO_SIZES = {
    "ucf": "annotations/ucf_video_sizes.json",
    "msad": "annotations/msad_video_sizes.json",
    "xdviolence": "annotations/xdviolence_video_sizes.json",
}

DEFAULT_NATIVE_SIZE = {
    "ucf": (240, 320),
    "msad": (720, 1280),
    "xdviolence": (320, 640),
}


def add_bool_arg(parser, name, default, help=None):
    """--flag / --no-flag pair. argparse.BooleanOptionalAction needs Python 3.9+,
    and the training env (stylegan) is 3.8."""
    dest = name.lstrip("-").replace("-", "_")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false",
                       help=argparse.SUPPRESS)
    parser.set_defaults(**{dest: default})


def load_patch_gt(path):
    """Per-frame patch GT, from a plain .npy or the packed .npz shipped with the repo.

    The labels are binary and very repetitive, so a bit-packed, deflated .npz is
    about five orders of magnitude smaller than the int64 .npy (10 KB vs 568 MB for
    UCF-Crime) and unpacks to exactly the same array. If `path` names a .npy that is
    not present, the .npz beside it is used instead, so the historical
    `--patch_gt frame_label/ucf_gt_patches_0.25.npy` keeps working.
    """
    if path.endswith(".npz") or (not os.path.exists(path) and
                                 os.path.exists(path[:-4] + ".npz")):
        packed = np.load(path if path.endswith(".npz") else path[:-4] + ".npz")
        return np.unpackbits(packed["gt"])[:int(packed["n"][0])].astype(np.int64)
    return np.load(path)


def save_patch_gt(path, patch_gt):
    """Write patch GT as a bit-packed .npz; see load_patch_gt."""
    flat = np.asarray(patch_gt).ravel().astype(bool)
    np.savez_compressed(path, gt=np.packbits(flat), n=np.array([flat.size]))


def find_optimal_threshold_youden(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    best = float(thresholds[np.argmax(tpr - fpr)])
    # roc_curve's first threshold is inf (a "predict nothing" operating point);
    # thresholding at inf would silently blank every prediction.
    if not np.isfinite(best):
        return float(np.max(y_scores))
    return best


def patches_to_bbox(patches, patch_size=16, image_size=128):
    """Tight axis-aligned bbox covering all active patches on the grid."""
    patches = np.asarray(patches, dtype=np.uint8).ravel()
    side = image_size // patch_size
    grid = patches.reshape(side, side)
    ys, xs = np.where(grid > 0)
    if len(xs) == 0:
        return None
    x1 = int(xs.min()) * patch_size
    y1 = int(ys.min()) * patch_size
    x2 = int(xs.max() + 1) * patch_size
    y2 = int(ys.max() + 1) * patch_size
    return [x1, y1, min(x2, image_size), min(y2, image_size)]


def compute_bbox_iou(bbox1, bbox2):
    if bbox1 is None or bbox2 is None:
        return 0.0
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union = area1 + area2 - inter
    return float(inter / union) if union > 0 else 0.0


def compute_iou(preds, gt, anomaly_only=True):
    """Binary patch IoU for one frame. Returns -1 when anomaly_only and gt is empty."""
    preds = np.asarray(preds, dtype=np.float64).ravel()
    gt = np.asarray(gt, dtype=np.float64).ravel()
    if anomaly_only:
        if gt.sum() == 0:
            return -1.0
        return float(np.sum(preds * gt) / (np.sum(preds + gt - preds * gt) + 1e-6))
    if preds.sum() == 0 and gt.sum() == 0:
        return 1.0
    return float(np.sum(preds * gt) / (np.sum(preds + gt - preds * gt) + 1e-6))


def compute_spatial_pauc_pap(patch_scores, patch_gt, patches_per_frame):
    """
    Spatial-only patch AUC / AP: raw patch scores, on frames that contain GT.

    No temporal weighting and no normal frames, so it only asks whether the
    highlighted patches are the anomalous ones. Chance level: AUC 0.5 and AP equal
    to the positive-patch rate (returned as the third value).
    """
    gt = np.asarray(patch_gt).reshape(-1, patches_per_frame)
    scores = np.asarray(patch_scores, dtype=np.float64).reshape(-1, patches_per_frame)
    has_gt = gt.sum(axis=1) > 0
    gt, scores = gt[has_gt].reshape(-1), scores[has_gt].reshape(-1)
    fpr, tpr, _ = roc_curve(gt, scores)
    return float(auc(fpr, tpr)), float(average_precision_score(gt, scores)), float(gt.mean())


def trapezoid_pap(gt, scores):
    """
    AP as the trapezoidal area under the precision-recall curve: the PAP formula of
    the original protocol, kept only to reproduce earlier numbers.

    Linear interpolation between PR points is optimistic when many scores are tied:
    a constant prediction gets far above chance (0.73 vs 0.45 on UCF GT frames).
    All reported AP values use the step-wise average_precision_score instead.
    """
    precision, recall, _ = precision_recall_curve(gt, scores)
    return float(auc(recall, precision))


def compute_pauc_pap(patch_scores, frame_scores, patch_gt, patches_per_frame):
    """
    Patch AUC / AP with temporal scores expanded to patch resolution (paper protocol).

    Pools every test frame, normal videos included, and multiplies patch scores by the
    frame's temporal score, so a strong temporal branch alone yields a high value.
    See compute_spatial_pauc_pap for the spatial-only counterpart.
    """
    frame_exp = np.repeat(np.asarray(frame_scores, dtype=np.float64), patches_per_frame)
    scores = np.asarray(patch_scores, dtype=np.float64) * frame_exp
    gt = np.asarray(patch_gt)

    fpr, tpr, _ = roc_curve(gt, scores)
    pauc = float(auc(fpr, tpr))
    pap = float(average_precision_score(gt, scores))
    return pauc, pap, trapezoid_pap(gt, scores)


def corners_to_xyxy(corners):
    xs = [float(c[0]) for c in corners]
    ys = [float(c[1]) for c in corners]
    return [min(xs), min(ys), max(xs), max(ys)]


def scale_box_to_image(box, vh, vw, image_size=128):
    sx, sy = image_size / float(vw), image_size / float(vh)
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def video_name_to_file_name(name, dataset="ucf"):
    name = str(name)
    if name.endswith(".mp4"):
        return name
    if dataset == "ucf":
        base = name.replace("_x264", "")
        return f"{base}_x264.mp4"
    return f"{name}.mp4"


def index_bbox_annotations(annotations):
    by_file = defaultdict(list)
    for entry in annotations:
        by_file[entry["file_name"]].append(entry)
    return by_file


def load_bbox_annotations(path):
    with open(path) as f:
        data = json.load(f)
    return index_bbox_annotations(data)


def load_video_sizes(path, default_size=None):
    if path and os.path.exists(path):
        with open(path) as f:
            raw = json.load(f)
        return {k: (int(v[0]), int(v[1])) for k, v in raw.items()}
    return {}


def union_boxes(boxes):
    if not boxes:
        return None
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def native_boxes_for_frame(entries, frame_idx):
    """Union of all annotation boxes covering frame_idx (native video coords)."""
    boxes = []
    for entry in entries:
        for box in entry.get("bounding_boxes", []):
            st, ed = int(box["start_frame"]), int(box["end_frame"])
            if frame_idx < st or frame_idx > ed:
                continue
            kfs = box["keyframes"]
            key = str(st) if str(st) in kfs else next(iter(kfs))
            boxes.append(corners_to_xyxy(kfs[key]))
    return union_boxes(boxes)


def build_gt_bboxes_from_annotations(
    ann_index,
    video_names,
    frames_count_per_video,
    dataset="ucf",
    video_sizes=None,
    default_size=(240, 320),
    image_size=128,
):
    """
    Per-frame GT boxes in image_size coords (list aligned with concatenated frames).
    None means no GT box on that frame.
    """
    video_sizes = video_sizes or {}
    out = []
    for name, n_frames in zip(video_names, frames_count_per_video):
        n_frames = int(n_frames)
        file_name = video_name_to_file_name(name, dataset=dataset)
        entries = ann_index.get(file_name, [])
        if not entries and file_name.replace("_x264", "") in ann_index:
            entries = ann_index[file_name.replace("_x264", "")]
        vh, vw = video_sizes.get(file_name, default_size)
        for f in range(n_frames):
            native = native_boxes_for_frame(entries, f)
            if native is None:
                out.append(None)
            else:
                out.append(scale_box_to_image(native, vh, vw, image_size=image_size))
    return out


def patches_to_bboxes(patches, patch_size=16, image_size=128):
    """patches_to_bbox for every row of (N, side*side): (N, 4) xyxy, NaN where no patch is active."""
    patches = np.asarray(patches)
    n, side = len(patches), image_size // patch_size
    grid = patches.reshape(n, side, side) > 0
    rows, cols = grid.any(axis=2), grid.any(axis=1)
    x1, y1 = cols.argmax(axis=1), rows.argmax(axis=1)
    x2 = side - cols[:, ::-1].argmax(axis=1)
    y2 = side - rows[:, ::-1].argmax(axis=1)
    boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float64) * patch_size
    boxes[~rows.any(axis=1)] = np.nan
    return boxes


def boxes_to_array(boxes):
    """List of xyxy boxes or None -> (N, 4) float array with NaN rows for None."""
    if isinstance(boxes, np.ndarray):
        return boxes
    empty = [np.nan] * 4
    return np.array([empty if b is None else b for b in boxes], dtype=np.float64).reshape(-1, 4)


def compute_bbox_ious(boxes1, boxes2):
    """compute_bbox_iou for paired (N, 4) boxes; NaN rows (no box) score 0."""
    w = np.minimum(boxes1[:, 2], boxes2[:, 2]) - np.maximum(boxes1[:, 0], boxes2[:, 0])
    h = np.minimum(boxes1[:, 3], boxes2[:, 3]) - np.maximum(boxes1[:, 1], boxes2[:, 1])
    ious = np.zeros(len(boxes1), dtype=np.float64)
    hit = (w > 0) & (h > 0)     # False for NaN
    b1, b2, inter = boxes1[hit], boxes2[hit], (w * h)[hit]
    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    ious[hit] = inter / (area1 + area2 - inter)
    return ious


def frame_ious(
    preds,
    gts,
    mode="bbox",
    patch_size=16,
    image_size=128,
    gt_bboxes_frame=None,
):
    """Per-frame IoU; -1 where GT has no active patches / no GT box."""
    preds = np.asarray(preds, dtype=np.float64)
    ious = np.full(len(preds), -1.0)
    if mode == "bbox" and gt_bboxes_frame is not None:
        gt_boxes = boxes_to_array(gt_bboxes_frame)
        has_gt = ~np.isnan(gt_boxes[:, 0])
        gt_boxes = gt_boxes[has_gt]
    else:
        gts = np.asarray(gts, dtype=np.float64)
        has_gt = gts.sum(axis=1) > 0
        gt_boxes = patches_to_bboxes(gts[has_gt], patch_size, image_size) if mode == "bbox" else None

    p = preds[has_gt]
    if mode == "bbox":
        ious[has_gt] = compute_bbox_ious(patches_to_bboxes(p, patch_size, image_size), gt_boxes)
    else:
        g = gts[has_gt]
        ious[has_gt] = (p * g).sum(axis=1) / ((p + g - p * g).sum(axis=1) + 1e-6)
    return ious


def compute_tiou(
    patch_scores,
    frame_scores,
    patch_gt,
    frames_count_per_video,
    video_names,
    temporal_threshold,
    patch_threshold=0.5,
    patches_per_frame=64,
    anomaly_frames_only=False,
    iou_mode="bbox",
    patch_size=16,
    image_size=128,
    gt_bboxes=None,
):
    """
    Temporal IoU as in patch_evaluation_topk.py.

    iou_mode:
      - "bbox" (paper default): convert pred patches to tight bboxes, then box IoU
      - "patch": binary patch-set IoU

    If gt_bboxes is provided (list of xyxy or None, length = sum(frames)), those
    boxes are used as GT for bbox mode (from quantized JSON annotations).
    Otherwise GT boxes are reconstructed from patch_gt.

    If anomaly_frames_only is True, only frames with a GT box enter the mean
    (temporal misses contribute 0). Default False matches the paper table
    (legacy UR-DMU protocol that can include zero contributions from
    non-anomaly frames when the temporal score is below threshold).
    """
    patch_scores = np.asarray(patch_scores, dtype=np.float64)
    frame_scores = np.asarray(frame_scores, dtype=np.float64)
    patch_gt = np.asarray(patch_gt, dtype=np.float64)
    thresholded = (patch_scores >= patch_threshold).astype(np.float64)

    tiou_values = []
    patch_cursor = 0
    frame_cursor = 0

    for n_frames, name in zip(frames_count_per_video, video_names):
        n_patches = int(n_frames) * patches_per_frame
        if "Normal" in name or "normal" in name:
            patch_cursor += n_patches
            frame_cursor += int(n_frames)
            continue

        preds = thresholded[patch_cursor:patch_cursor + n_patches].reshape(int(n_frames), patches_per_frame)
        gts = patch_gt[patch_cursor:patch_cursor + n_patches].reshape(int(n_frames), patches_per_frame)
        temporal = frame_scores[frame_cursor:frame_cursor + int(n_frames)].copy()
        temporal_bin = (temporal >= temporal_threshold).astype(np.float64)

        gt_slice = None
        if gt_bboxes is not None:
            gt_slice = gt_bboxes[frame_cursor:frame_cursor + int(n_frames)]

        ious = frame_ious(
            preds,
            gts,
            mode=iou_mode,
            patch_size=patch_size,
            image_size=image_size,
            gt_bboxes_frame=gt_slice,
        )

        if anomaly_frames_only:
            valid = ious >= 0
            if valid.any():
                tiou_values.extend((ious[valid] * temporal_bin[valid]).tolist())
        else:
            scored = ious * temporal_bin
            tiou_values.extend(scored[scored >= 0].tolist())

        patch_cursor += n_patches
        frame_cursor += int(n_frames)

    if not tiou_values:
        return 0.0, 0
    return float(np.mean(tiou_values)), len(tiou_values)


def shuffle_patches(scores, groups, rng):
    """
    Random-patch counterpart of (N, P) patch scores: the same values, moved to random patches.

    One permutation of the P patch positions is drawn per group (video) and applied to
    all of its frames. The prediction keeps everything except where it points: the
    score distribution, the number of patches above any threshold, and how steady the
    map is over time. Drawing per video rather than per frame leaves the expected
    score unchanged but gives an honest spread, since frames of a video share their GT.
    """
    scores = np.asarray(scores)
    names, group_of = np.unique(np.asarray(groups), return_inverse=True)
    perms = np.argsort(rng.random((len(names), scores.shape[1])), axis=1)
    return np.take_along_axis(scores, perms[group_of.reshape(-1)], axis=1)


def summarize_draws(values):
    """Mean and sample std over random draws."""
    return {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}


def random_patch_baseline(
    patch_scores,
    frame_scores,
    patch_gt,
    frames_count_per_video,
    video_names,
    temporal_threshold,
    patches_per_frame,
    patch_thresholds,
    n_draws=20,
    seed=0,
    gt_bboxes=None,
    **tiou_kwargs,
):
    """
    Spatial PAUC/PAP and TIoU of the same predictions with patches shuffled per video.

    TIoU has no fixed chance level: it depends on how many patches a map activates and
    on the temporal gate. Shuffling keeps both, so each threshold gets the random score
    it has to beat. Returns the layout of evaluate_patch_localization, with a
    {"mean", "std"} over draws at every leaf.
    """
    if n_draws < 2:
        raise ValueError(f"n_draws must be at least 2 to give a std, got {n_draws}")
    counts = np.asarray(frames_count_per_video, dtype=np.int64)
    video_of_frame = np.repeat(np.arange(len(counts)), counts)
    # Normal videos have no GT and do not enter TIoU, so shuffling them changes nothing.
    keep_video = np.array(["normal" not in n.lower() for n in video_names])
    keep = keep_video[video_of_frame]
    scores = np.asarray(patch_scores).reshape(-1, patches_per_frame)[keep]
    gt = np.asarray(patch_gt).reshape(-1, patches_per_frame)[keep]
    temporal = np.asarray(frame_scores)[keep]
    groups = video_of_frame[keep]
    names = [n for n, k in zip(video_names, keep_video) if k]
    if gt_bboxes is not None:
        gt_bboxes = boxes_to_array(gt_bboxes)[keep]

    rng = np.random.default_rng(seed)
    paucs, paps = [], []
    tious = {thr: [] for thr in patch_thresholds}
    for _ in range(n_draws):
        shuffled = shuffle_patches(scores, groups, rng)
        pauc, pap, _ = compute_spatial_pauc_pap(shuffled, gt, patches_per_frame)
        paucs.append(pauc)
        paps.append(pap)
        for thr in patch_thresholds:
            tiou, _ = compute_tiou(
                shuffled.reshape(-1), temporal, gt.reshape(-1), counts[keep_video], names,
                temporal_threshold=temporal_threshold, patch_threshold=thr,
                patches_per_frame=patches_per_frame, gt_bboxes=gt_bboxes, **tiou_kwargs,
            )
            tious[thr].append(tiou)
    return {"n_draws": n_draws, "spatial_pauc": summarize_draws(paucs),
            "spatial_pap": summarize_draws(paps),
            "tiou": {thr: summarize_draws(v) for thr, v in tious.items()}}


def json_ready(results):
    """Results of evaluate_patch_localization with thresholds as string keys."""
    out = dict(results, tiou={f"{k:.6g}": v for k, v in results["tiou"].items()})
    if "random" in results:
        out["random"] = json_ready(results["random"])
    return out


def evaluate_patch_localization(
    patch_scores,
    frame_scores,
    patch_gt,
    frames_count_per_video,
    video_names,
    temporal_threshold,
    patches_per_frame,
    patch_thresholds=(0.5, 0.1, 0.7),
    anomaly_frames_only=False,
    iou_mode="bbox",
    patch_size=16,
    image_size=128,
    gt_bboxes=None,
    random_draws=20,
):
    """
    Report PAUC/PAP and TIoU at several patch score thresholds.

    Spatial PAUC/PAP and TIoU are reported beside random_patch_baseline over
    `random_draws` draws; 0 skips the baseline.
    """
    if gt_bboxes is not None:
        gt_bboxes = boxes_to_array(gt_bboxes)
    pauc, pap, pap_trapezoid = compute_pauc_pap(patch_scores, frame_scores, patch_gt, patches_per_frame)
    print(f"PAUC: {pauc:.4f}, PAP: {pap:.4f}  (temporal-weighted, all test frames; "
          f"legacy trapezoidal PAP {pap_trapezoid:.4f})")
    s_pauc, s_pap, pos_rate = compute_spatial_pauc_pap(patch_scores, patch_gt, patches_per_frame)
    print(f"Spatial PAUC: {s_pauc:.4f}, spatial PAP: {s_pap:.4f}  "
          f"(patch scores only, GT frames only; chance AUC 0.5, AP {pos_rate:.4f})")

    results = {"pauc": pauc, "pap": pap, "pap_trapezoid_legacy": pap_trapezoid,
               "spatial_pauc": s_pauc, "spatial_pap": s_pap,
               "spatial_pap_chance": pos_rate, "anomaly_frames_only": bool(anomaly_frames_only),
               "iou_mode": iou_mode, "n_frames": int(len(frame_scores)), "tiou": {}}
    if random_draws:
        rand = results["random"] = random_patch_baseline(
            patch_scores, frame_scores, patch_gt, frames_count_per_video, video_names,
            temporal_threshold, patches_per_frame, patch_thresholds, n_draws=random_draws,
            gt_bboxes=gt_bboxes, anomaly_frames_only=anomaly_frames_only,
            iou_mode=iou_mode, patch_size=patch_size, image_size=image_size,
        )
        print(f"  random patches ({random_draws} draws): "
              f"spatial PAUC {rand['spatial_pauc']['mean']:.4f} +- {rand['spatial_pauc']['std']:.4f}, "
              f"spatial PAP {rand['spatial_pap']['mean']:.4f} +- {rand['spatial_pap']['std']:.4f}")
    for thr in patch_thresholds:
        tiou, n = compute_tiou(
            patch_scores,
            frame_scores,
            patch_gt,
            frames_count_per_video,
            video_names,
            temporal_threshold=temporal_threshold,
            patch_threshold=thr,
            patches_per_frame=patches_per_frame,
            anomaly_frames_only=anomaly_frames_only,
            iou_mode=iou_mode,
            patch_size=patch_size,
            image_size=image_size,
            gt_bboxes=gt_bboxes,
        )
        mode = "anomaly frames" if anomaly_frames_only else "legacy"
        src = "json-gt" if (gt_bboxes is not None and iou_mode == "bbox") else "patch-gt"
        line = f"TIoU-{iou_mode} (%) @ {thr} ({mode}, {src}): {tiou * 100:.4f}  [n={n}]"
        if random_draws:
            chance = rand["tiou"][thr]
            line += f"  random patches {chance['mean'] * 100:.4f} +- {chance['std'] * 100:.4f}"
        print(line)
        results["tiou"][thr] = tiou
    return results
