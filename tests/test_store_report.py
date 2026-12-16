"""Tests for combining cameras and time ranges into one store report."""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from store_report import Recording, build_report, make_pdf, minutes_in_range  # noqa: E402

START = datetime(2026, 12, 15, 17, 0)


def test_minutes_in_range_picks_overlapping_minutes():
    minutes = np.array([0, 1, 2, 3, 4])
    # video starts 17:00; range 17:01:30 - 17:03:00 -> minutes 1 and 2
    chosen = minutes_in_range(START, minutes, datetime(2026, 12, 15, 17, 1, 30), datetime(2026, 12, 15, 17, 3))
    assert chosen.tolist() == [False, True, True, False, False]


def test_minutes_in_range_outside_video_is_empty():
    chosen = minutes_in_range(START, np.array([0, 1]), datetime(2026, 12, 15, 9), datetime(2026, 12, 15, 10))
    assert not chosen.any()


@pytest.fixture
def two_cameras(tmp_path):
    """Two analysed 'recordings' made with a fake detector, ~4 s long each."""
    sv = pytest.importorskip("supervision")
    import cv2
    from crowd_heatmap import analyze_video

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for _ in range(80):
        writer.write(np.full((240, 320, 3), 120, np.uint8))
    writer.release()

    class Fake:
        threshold = 0.4

        def __init__(self, people):
            self.people = people

        def detect(self, frame):
            boxes = [[20 + 60 * i, 100, 50 + 60 * i, 200] for i in range(self.people)]
            return sv.Detections(
                xyxy=np.array(boxes, float).reshape(-1, 4),
                confidence=np.full(self.people, 0.9),
                class_id=np.ones(self.people, int),
            )

    recordings = []
    for name, people in [("Entrance", 2), ("Checkout", 3)]:
        out = tmp_path / name
        analyze_video(video, Fake(people), out, frame_stride=2, save_video=False)
        recordings.append(Recording(camera=name, start=START, output_dir=out))
    return recordings


def test_report_combines_cameras_in_time_range(two_cameras):
    report = build_report(two_cameras, START, datetime(2026, 12, 15, 18, 0))
    by_name = {c.camera: c for c in report.cameras}
    assert set(by_name) == {"Entrance", "Checkout"}
    assert by_name["Entrance"].visitors == 2
    assert by_name["Checkout"].visitors == 3
    assert report.total_visitors == 5
    assert report.busiest_hour() == datetime(2026, 12, 15, 17, 0)
    assert by_name["Checkout"].heat.sum() > 0
    image = by_name["Checkout"].heatmap_image("people")
    assert image.shape == (240, 320, 3)
    table = report.camera_table()
    assert list(table["Visitors"]) == [3, 2]          # sorted by camera name


def test_report_for_time_with_no_recording_is_empty(two_cameras):
    report = build_report(two_cameras, datetime(2026, 12, 15, 9), datetime(2026, 12, 15, 10))
    assert report.total_visitors == 0
    assert all(c.heat is None for c in report.cameras)
    assert report.busiest_hour() is None
    assert report.cameras[0].heatmap_image() is None


def test_report_rejects_end_before_start(two_cameras):
    with pytest.raises(ValueError):
        build_report(two_cameras, START, START)


def test_pdf_is_created(two_cameras):
    report = build_report(two_cameras, START, datetime(2026, 12, 15, 18, 0))
    pdf = make_pdf(report, "Test Store", kind="dwell")
    assert pdf.startswith(b"%PDF")
    assert len(pdf) > 5000
