"""Tests for the crowd heatmap helpers. No AI model needed. Run:  pytest -v"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowd_heatmap import (  # noqa: E402
    Zone,
    ZoneCounter,
    accumulate_heat,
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


def test_accumulate_heat_adds_one_per_person_and_clips_outside_points():
    heat = np.zeros((10, 10), dtype=np.float32)
    accumulate_heat(heat, np.array([[2, 3], [2, 3], [50, 50], [-5, 0]]))
    assert heat[3, 2] == 2        # same spot twice
    assert heat[9, 9] == 1        # outside -> clipped to bottom-right corner
    assert heat[0, 0] == 1        # negative -> clipped to left edge
    assert heat.sum() == 4


def test_render_heatmap_keeps_background_where_nobody_stood():
    heat = np.zeros((100, 100), dtype=np.float32)
    heat[50, 50] = 10
    background = np.full((100, 100, 3), 200, dtype=np.uint8)
    out = render_heatmap(heat, background)
    assert out.shape == background.shape
    assert (out[0, 0] == background[0, 0]).all()          # far corner unchanged
    assert not (out[50, 50] == background[50, 50]).all()  # hot spot coloured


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
