"""Letterbox detection, cropping and GT remapping, on small synthetic videos and the shipped labels."""

import argparse
import json
import os

import cv2
import numpy as np
import pytest

from tools import crop_videos, letterbox, noletterbox_gt


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, N_FRAMES = 320, 240, 40


def write_video(path, size=(W, H), bars=(0, 0, 0, 0), dark=False):
    """Moving texture inside `bars` = (left, top, right, bottom) black margins."""
    w, h = size
    rng = np.random.default_rng(0)
    low, high = (0, 60) if dark else (60, 255)
    texture = cv2.resize(rng.integers(low, high, (h // 8, w // 8, 3), dtype=np.uint8), (w, h),
                         interpolation=cv2.INTER_NEAREST)
    writer = crop_videos.open_writer(str(path), w, h, 25)
    left, top, right, bottom = bars
    for t in range(N_FRAMES):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[top:h - bottom, left:w - right] = np.roll(texture, 4 * t, axis=1)[top:h - bottom, left:w - right]
        writer.send(frame)
    writer.close()


@pytest.mark.parametrize("bars", [(0, 30, 0, 30), (40, 0, 24, 0), (28, 30, 28, 20)])
def test_detects_bars(tmp_path, bars):
    write_video(tmp_path / "v.mp4", bars=bars)
    _, result = letterbox.detect_one("v.mp4", str(tmp_path), n_samples=16)
    assert result["letterboxed"]
    left, top, right, bottom = bars
    x1, y1, x2, y2 = result["crop"]
    # No bar pixel survives, and at most a few scene lines are lost to compression and rounding.
    for lost in (x1 - left, y1 - top, (W - right) - x2, (H - bottom) - y2):
        assert 0 <= lost <= 4
    assert (x2 - x1) % 2 == 0 and (y2 - y1) % 2 == 0


@pytest.mark.parametrize("dark", [False, True])
def test_full_frame_content_is_not_cropped(tmp_path, dark):
    write_video(tmp_path / "v.mp4", dark=dark)
    _, result = letterbox.detect_one("v.mp4", str(tmp_path), n_samples=16)
    assert not result["letterboxed"]
    assert result["crop"] == [0, 0, W, H]


@pytest.fixture
def folders(tmp_path):
    dirs = {k: str(tmp_path / k) for k in ("src_native", "src_128", "out_native", "out_128")}
    for d in dirs.values():
        os.makedirs(d)
    return argparse.Namespace(overwrite=False, **dirs)


def test_crop_keeps_frame_count(folders):
    write_video(os.path.join(folders.src_native, "v.mp4"), bars=(0, 30, 0, 30))
    _, result = crop_videos.process("v.mp4", [0, 32, W, 208], folders)
    assert result == {"status": "cropped", "frames": N_FRAMES}
    for folder, size in ((folders.out_native, (W, 176)), (folders.out_128, (128, 128))):
        path = os.path.join(folder, "v.mp4")
        assert crop_videos.frame_counts(path) == (N_FRAMES, N_FRAMES)
        cap = cv2.VideoCapture(path)
        assert (int(cap.get(3)), int(cap.get(4))) == size
        cap.release()


def test_uncropped_video_is_byte_identical(folders):
    write_video(os.path.join(folders.src_native, "v.mp4"))
    write_video(os.path.join(folders.src_128, "v.mp4"), size=(128, 128))
    _, result = crop_videos.process("v.mp4", [0, 0, W, H], folders)
    assert result == {"status": "linked"}
    for src, out in ((folders.src_native, folders.out_native), (folders.src_128, folders.out_128)):
        with open(os.path.join(src, "v.mp4"), "rb") as a, open(os.path.join(out, "v.mp4"), "rb") as b:
            assert a.read() == b.read()


def test_crop_box():
    crop = [40, 30, 280, 210]
    assert noletterbox_gt.crop_box([100, 90, 200, 150], crop) == [60, 60, 160, 120]   # shifted
    assert noletterbox_gt.crop_box([0, 0, 320, 240], crop) == [0, 0, 240, 180]        # clipped
    assert noletterbox_gt.crop_box([0, 0, 30, 240], crop) is None                     # inside a bar
    assert noletterbox_gt.crop_box([10, 20, 30, 40], [0, 0, W, H]) == [10, 20, 30, 40]


def test_box_covering_the_crop_labels_every_patch():
    def labels(crop):
        entry = {"bounding_boxes": [{"start_frame": 1, "end_frame": 2, "keyframes": {
            k: [[40, 30], [280, 30], [280, 210], [40, 210]] for k in ("1", "2")}}]}
        stats = {"boxes_outside_crop": 0, "boxes_collapsed": 0}
        return noletterbox_gt.patch_gt_for_video([entry], 4, crop, stats).reshape(4, 64).sum(axis=1)

    assert labels([40, 30, 280, 210]).tolist() == [0, 64, 64, 0]
    assert 0 < labels([0, 0, W, H])[1] < 64


@pytest.mark.parametrize("variant", ["", "noletterbox"])
def test_reproduces_shipped_boxes(variant):
    """Without crops the original quantized boxes come back; with the shipped crops, the remapped ones."""
    ann = os.path.join(REPO, "annotations")
    with open(os.path.join(ann, "merged_ucf_crime_original.json")) as f:
        original = json.load(f)
    crops = {}
    if variant:
        with open(os.path.join(ann, variant, "ucf_crops.json")) as f:
            crops = json.load(f)
    quantized, _, _ = noletterbox_gt.build_quantized(crops, original)
    with open(os.path.join(ann, variant, "merged_ucf_crime_0.25_quantized.json")) as f:
        assert quantized == json.load(f)
