"""Tests for the crowd heatmap helpers. No AI model needed. Run:  pytest -v"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowd_heatmap import (  # noqa: E402
    Zone,
    ZoneCounter,
    accumulate_footprints,
    foot_points,
    parse_zones,
    render_heatmap,
    summarize_timeline,
)


def test_foot_points_are_bottom_centre_of_boxes():
    boxes = np.array([[10, 20, 30, 100], [0, 0, 50, 50]])
    assert foot_points(boxes).tolist() == [[20, 100], [25, 50]]


def test_foot_points_with_no_people():
    assert foot_points(np.zeros((0, 4))).shape == (0, 2)


def test_footprints_add_heat_under_each_person_and_ignore_off_frame_boxes():
    heat = np.zeros((100, 100), dtype=np.float32)
    accumulate_footprints(heat, np.array([
        [40, 20, 60, 80],       # person standing at (50, 80)
        [40, 20, 60, 80],       # same spot again -> twice the heat
        [500, 500, 520, 560],   # completely outside the frame
    ]))
    assert heat[80, 50] == 2
    assert heat[80, 60] == 2         # footprint is wider than one pixel
    assert heat[20, 50] == 0         # no heat at the head
    assert heat.max() == 2


def test_footprints_near_edge_are_clipped_not_crashing():
    heat = np.zeros((50, 50), dtype=np.float32)
    accumulate_footprints(heat, np.array([[-10, 0, 10, 49]]))
    assert heat[49, 0] == 1


def test_render_heatmap_keeps_background_where_nobody_stood():
    heat = np.zeros((100, 100), dtype=np.float32)
    heat[50, 50] = 10
    background = np.full((100, 100, 3), 200, dtype=np.uint8)
    for style in ["smooth", "precise"]:
        out = render_heatmap(heat, background, style)
        assert out.shape == background.shape
        assert (out[0, 0] == background[0, 0]).all()          # far corner unchanged
        assert not (out[50, 50] == background[50, 50]).all()  # hot spot coloured


def test_smooth_style_colours_quiet_areas_that_precise_hides():
    heat = np.zeros((200, 200), dtype=np.float32)
    heat[100, 100] = 100      # very busy spot
    heat[100, 140] = 3        # rarely visited spot
    background = np.full((200, 200, 3), 200, dtype=np.uint8)
    smooth = render_heatmap(heat, background, "smooth")
    precise = render_heatmap(heat, background, "precise")
    assert not (smooth[100, 140] == background[100, 140]).all()
    assert (precise[100, 140] == background[100, 140]).all()


def test_render_heatmap_with_empty_heat_returns_background():
    background = np.full((20, 20, 3), 7, dtype=np.uint8)
    out = render_heatmap(np.zeros((20, 20), dtype=np.float32), background)
    assert (out == background).all()


def test_parse_zones_converts_percent_to_pixels():
    zones = parse_zones("Entrance: 0, 0, 50, 50\n\nCheckout: 50,50,100,100", 200, 100)
    assert zones == [Zone("Entrance", 0, 0, 100, 50), Zone("Checkout", 100, 50, 200, 100)]


def test_parse_zones_empty_text_means_no_zones():
    assert parse_zones("   \n", 100, 100) == []


@pytest.mark.parametrize("text", [
    "Entrance 0,0,50,50",          # missing colon
    "Entrance: 0,0,50",            # 3 numbers
    "Entrance: a,b,c,d",           # not numbers
    "Entrance: 50,0,10,50",        # left > right
    "Entrance: 0,0,150,50",        # over 100%
    "A: 0,0,10,10\nA: 0,0,20,20",  # duplicate name
])
def test_parse_zones_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_zones(text, 100, 100)


def test_zone_counter_counts_unique_visitors_and_dwell():
    counter = ZoneCounter([Zone("Checkout", 0, 0, 50, 50)])
    # person 1 inside for 3 steps, person 2 inside once, person 3 always outside
    counter.update(np.array([1, 3]), np.array([[10, 10], [90, 90]]), 0.5)
    counter.update(np.array([1, 2]), np.array([[10, 10], [20, 20]]), 0.5)
    counter.update(np.array([1]), np.array([[10, 10]]), 0.5)
    assert counter.stats() == [{
        "zone": "Checkout",
        "visitors": 2,
        "avg_dwell_s": 1.0,            # (1.5 + 0.5) / 2
        "total_person_seconds": 2.0,
    }]


def test_zone_counter_with_no_visitors():
    counter = ZoneCounter([Zone("Dairy", 0, 0, 10, 10)])
    assert counter.stats()[0]["visitors"] == 0
    assert counter.stats()[0]["avg_dwell_s"] == 0.0


def test_summarize_timeline_finds_peak_and_average():
    assert summarize_timeline([(0.0, 2), (1.0, 6), (2.0, 4)]) == {
        "peak_count": 6, "peak_time_s": 1.0, "avg_count": 4.0,
    }


def test_summarize_empty_timeline():
    assert summarize_timeline([])["peak_count"] == 0


def test_full_video_analysis_with_fake_detector(tmp_path):
    """Whole pipeline (video in -> heatmap, csv, video out) without the AI model."""
    sv = pytest.importorskip("supervision")
    import cv2
    from crowd_heatmap import analyze_video

    video = tmp_path / "store.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for _ in range(80):
        writer.write(np.full((240, 320, 3), 120, np.uint8))
    writer.release()

    class FakeDetector:
        threshold = 0.4

        def __init__(self):
            self.calls = 0

        def detect(self, frame):
            self.calls += 1
            x = 10 + self.calls * 3          # person 1 walks right
            return sv.Detections(
                xyxy=np.array([[x, 50, x + 30, 130], [200, 100, 230, 200]], float),
                confidence=np.array([0.9, 0.8]),
                class_id=np.array([1, 1]),
            )

    result = analyze_video(
        video, FakeDetector(), tmp_path / "out",
        frame_stride=2, zones_text="Right: 50, 0, 100, 100",
    )

    assert result.frames_processed == 40
    assert result.unique_people == 2
    assert result.peak_count == 2
    assert result.zone_rows[0]["zone"] == "Right"
    assert result.zone_rows[0]["visitors"] == 1     # only the standing person
    for name in ["heatmap.png", "heatmap_precise.png", "annotated.mp4", "timeline.csv", "zones.csv"]:
        assert (tmp_path / "out" / name).exists()
