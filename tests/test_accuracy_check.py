"""Tests for accuracy_check.py (no AI model needed)."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from accuracy_check import (  # noqa: E402
    box_iou,
    box_metrics,
    count_metrics,
    export_frames,
    main,
    match_boxes,
    read_yolo_labels,
    sample_frames,
    score_count_folder,
    score_yolo_folder,
    verdict,
)


class BoxesDetector:
    """Fake detector that returns fixed boxes."""

    threshold = 0.4

    def __init__(self, boxes):
        self.boxes = np.asarray(boxes, float).reshape(-1, 4)

    def detect(self, image):
        return type("D", (), {"xyxy": self.boxes, "__len__": lambda s: len(self.boxes)})()


def _video(path, frames=40, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 5, np.uint8))
    writer.release()


def test_count_metrics_perfect():
    m = count_metrics([3, 5, 0], [3, 5, 0])
    assert m["count_accuracy_pct"] == 100.0
    assert m["exact_pct"] == 100.0
    assert m["bias"] == 0


def test_count_metrics_with_misses():
    m = count_metrics([10, 10], [8, 10])          # missed 2 of 20 people
    assert m["count_accuracy_pct"] == 90.0
    assert m["exact_pct"] == 50.0
    assert m["within_one_pct"] == 50.0
    assert m["mean_error"] == 1.0
    assert m["bias"] == -1.0                       # model misses people


def test_count_metrics_never_below_zero_and_empty_store():
    assert count_metrics([1], [10])["count_accuracy_pct"] == 0.0
    assert count_metrics([0, 0], [0, 0])["count_accuracy_pct"] == 100.0
    assert count_metrics([0], [2])["count_accuracy_pct"] == 0.0


def test_count_metrics_rejects_bad_input():
    with pytest.raises(ValueError):
        count_metrics([], [])
    with pytest.raises(ValueError):
        count_metrics([1, 2], [1])


def test_box_iou_and_matching():
    truth = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    pred = np.array([[1, 1, 10, 10], [50, 50, 60, 60]])
    iou = box_iou(pred, truth)
    assert iou[0, 0] == pytest.approx(0.81)
    assert iou[1].max() == 0
    assert match_boxes(pred, truth) == (1, 1, 1)
    assert match_boxes(np.zeros((0, 4)), truth) == (0, 0, 2)


def test_one_box_cannot_match_two_people():
    truth = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    assert match_boxes(np.array([[0, 0, 10, 10]]), truth) == (1, 0, 1)


def test_box_metrics_precision_recall_f1():
    truth = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    pred = np.array([[0, 0, 10, 10], [50, 50, 60, 60]])
    m = box_metrics([(pred, truth)])
    assert m["precision_pct"] == 50.0
    assert m["recall_pct"] == 50.0
    assert m["f1_pct"] == 50.0


def test_read_yolo_labels_keeps_only_person(tmp_path):
    label = tmp_path / "a.txt"
    label.write_text("0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n")
    boxes = read_yolo_labels(label, 100, 200, person_class=0)
    assert boxes.tolist() == [[40, 60, 60, 140]]
    assert len(read_yolo_labels(tmp_path / "missing.txt", 100, 100)) == 0


def test_sample_and_export_frames(tmp_path):
    video = tmp_path / "v.mp4"
    _video(video)
    frames = sample_frames(video, 5)
    assert len(frames) == 5
    assert frames[0][0] > 0 and frames[-1][0] < 39          # spread, not the very ends
    csv_path = export_frames(video, tmp_path / "out", 4)
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 4 and rows[0]["true_count"] == ""
    assert (tmp_path / "out" / rows[0]["image"]).exists()


def test_score_count_folder_uses_filled_rows_only(tmp_path):
    video = tmp_path / "v.mp4"
    _video(video)
    csv_path = export_frames(video, tmp_path / "out", 3)
    rows = list(csv.DictReader(open(csv_path)))
    rows[0]["true_count"] = "2"
    rows[1]["true_count"] = "3"                       # row 3 left empty -> skipped
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    metrics, per_frame = score_count_folder(tmp_path / "out", BoxesDetector([[0, 0, 5, 5], [6, 6, 9, 9]]))
    assert metrics["frames"] == 2
    assert [r["difference"] for r in per_frame] == [0, -1]
    assert metrics["count_accuracy_pct"] == 80.0


def test_score_yolo_folder(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    cv2.imwrite(str(images / "a.jpg"), np.zeros((100, 100, 3), np.uint8))
    (labels / "a.txt").write_text("0 0.1 0.1 0.2 0.2\n0 0.7 0.7 0.2 0.2\n")

    boxes, counts, rows = score_yolo_folder(images, labels, BoxesDetector([[0, 0, 20, 20]]))
    assert boxes["found_correctly"] == 1 and boxes["missed_people"] == 1
    assert boxes["precision_pct"] == 100.0 and boxes["recall_pct"] == 50.0
    assert counts["true_people"] == 2 and rows[0]["model_count"] == 1


def test_verdict_levels():
    assert verdict(95).startswith("Very good")
    assert verdict(50).startswith("Poor")


def test_command_line_extract(tmp_path, capsys):
    video = tmp_path / "v.mp4"
    _video(video)
    main(["extract", str(video), "--frames", "3", "--out", str(tmp_path / "t")])
    assert (tmp_path / "t" / "counts.csv").exists()
    assert "true_count" in capsys.readouterr().out
