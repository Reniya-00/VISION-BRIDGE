"""Tests for the crowd heatmap helpers. No AI model needed. Run:  pytest -v"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crowd_heatmap import (  # noqa: E402
    VisitTracker,
    Zone,
    ZoneCounter,
    is_still,
    period_seconds,
    visitors_per_period,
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


def test_full_style_colours_the_whole_picture():
    heat = np.zeros((100, 100), dtype=np.float32)
    heat[50, 50] = 10
    background = np.full((100, 100, 3), 200, dtype=np.uint8)
    out = render_heatmap(heat, background, "full")
    assert not (out[0, 0] == background[0, 0]).all()      # empty corner tinted blue
    assert out[0, 0, 0] > out[0, 0, 2]                    # blue, not red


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
    still = {row["still_s"] for row in result.visit_rows}
    assert len(result.visit_rows) == 2
    assert max(still) > 3.0      # standing person: almost the whole 4 s
    assert min(still) == 0.0     # walking person: never still
    for name in ["heatmap.png", "heatmap_precise.png", "heatmap_dwell.png", "visitors.csv", "annotated.mp4", "timeline.csv", "zones.csv"]:
        assert (tmp_path / "out" / name).exists()


def test_is_still_compares_speed_to_box_width():
    # box 40 px wide, 1 second: moving 4 px = 0.1 widths/s -> still
    assert is_still([100, 100], [104, 100], 40, 1.0)
    # moving 40 px in 1 s = 1 width/s -> walking
    assert not is_still([100, 100], [140, 100], 40, 1.0)
    assert not is_still([100, 100], [100, 100], 40, 0.0)


def test_visit_tracker_records_visits_and_still_time_and_dwell_heat():
    dwell = np.zeros((200, 200), dtype=np.float32)
    visits = VisitTracker()
    standing = [50, 50, 90, 150]                    # same box every step
    for step in range(4):
        walking = [10 + step * 40, 0, 50 + step * 40, 60]
        visits.update(
            np.array([1, 2, -1]),
            np.array([standing, walking, [0, 0, 10, 10]], float),
            t=step * 0.5, seconds_per_step=0.5, dwell_heat=dwell,
        )
    rows = {r["track_id"]: r for r in visits.rows(0.5)}
    assert set(rows) == {1, 2}                      # unconfirmed (-1) ignored
    assert rows[1]["first_seen_s"] == 0.0 and rows[1]["last_seen_s"] == 1.5
    assert rows[1]["visit_s"] == 2.0
    assert rows[1]["still_s"] == 1.5                # still after the first step
    assert rows[2]["still_s"] == 0.0
    assert dwell[150, 70] == 1.5                    # heat under the standing person
    assert dwell[60, 30] == 0                       # none under the walker


def test_period_seconds_picks_chart_period_from_video_length():
    assert period_seconds(5 * 60) == 60
    assert period_seconds(90 * 60) == 600
    assert period_seconds(5 * 3600) == 3600


def test_visitors_per_period_groups_by_first_seen_and_fills_gaps():
    visits = [
        {"first_seen_s": 10, "visit_s": 30, "still_s": 10},
        {"first_seen_s": 50, "visit_s": 10, "still_s": 0},
        {"first_seen_s": 130, "visit_s": 60, "still_s": 20},
    ]
    assert visitors_per_period(visits, 60) == [
        {"period_start_s": 0, "visitors": 2, "avg_visit_s": 20.0, "avg_still_s": 5.0},
        {"period_start_s": 60, "visitors": 0, "avg_visit_s": 0.0, "avg_still_s": 0.0},
        {"period_start_s": 120, "visitors": 1, "avg_visit_s": 60.0, "avg_still_s": 20.0},
    ]
    assert visitors_per_period([], 60) == []


def test_stride_for_rate_turns_frames_per_second_into_skip_count():
    from crowd_heatmap import stride_for_rate
    assert stride_for_rate(30, 2) == 15
    assert stride_for_rate(25, 1) == 25
    assert stride_for_rate(10, 30) == 1      # never below 1
    assert stride_for_rate(0, 1) == 25       # unknown fps -> assume 25
    with pytest.raises(ValueError):
        stride_for_rate(30, 0)


def test_analysis_without_annotated_video_is_allowed(tmp_path):
    sv = pytest.importorskip("supervision")
    import cv2
    from crowd_heatmap import analyze_video

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    class NoPeople:
        threshold = 0.4

        def detect(self, frame):
            return sv.Detections.empty()

    result = analyze_video(video, NoPeople(), tmp_path / "out", frame_stride=5, save_video=False)
    assert result.frames_processed == 4
    assert result.peak_count == 0
    assert not (tmp_path / "out" / "annotated.mp4").exists()
    assert (tmp_path / "out" / "heatmap.png").exists()


def _fake_rfdetr(monkeypatch, inference_works: bool, cuda: bool = True):
    """Stand-in rfdetr + torch modules so PersonDetector can be tested without the model."""
    import types

    calls = []

    class FakePredictor:
        def predict(self, image, threshold):
            calls.append("fast")
            return "fast-result"

    class FakeModel:
        def predict(self, image, threshold):
            calls.append("normal")
            return "normal-result"

        def inference(self, **options):
            if not inference_works:
                raise RuntimeError("cannot compile here")
            return FakePredictor()

    rfdetr = types.ModuleType("rfdetr")
    rfdetr.RFDETRNano = FakeModel
    assets = types.ModuleType("rfdetr.assets")
    coco = types.ModuleType("rfdetr.assets.coco_classes")
    coco.COCO_CLASSES = {1: "person", 2: "bicycle"}
    torch = types.ModuleType("torch")
    torch.float16 = "float16"
    torch.cuda = types.SimpleNamespace(is_available=lambda: cuda)

    for name, module in [("rfdetr", rfdetr), ("rfdetr.assets", assets),
                         ("rfdetr.assets.coco_classes", coco), ("torch", torch)]:
        monkeypatch.setitem(sys.modules, name, module)
    return calls


def test_detector_uses_fast_gpu_mode_when_available(monkeypatch):
    from crowd_heatmap import PersonDetector
    _fake_rfdetr(monkeypatch, inference_works=True)
    detector = PersonDetector("nano")
    assert detector.mode.startswith("GPU, fast")
    assert detector.person_class_id == 1
    assert detector._predict(None, threshold=0.4) == "fast-result"


def test_detector_falls_back_to_normal_mode_if_fast_mode_fails(monkeypatch):
    from crowd_heatmap import PersonDetector
    _fake_rfdetr(monkeypatch, inference_works=False)
    detector = PersonDetector("nano")
    assert detector.mode == "GPU"
    assert detector._predict(None, threshold=0.4) == "normal-result"


def test_detector_reports_cpu_when_no_gpu(monkeypatch):
    from crowd_heatmap import PersonDetector
    _fake_rfdetr(monkeypatch, inference_works=True, cuda=False)
    assert PersonDetector("nano").mode.startswith("CPU")


def test_clean_background_removes_moving_people():
    from crowd_heatmap import clean_background
    store = np.full((60, 100, 3), 200, np.uint8)
    frames = []
    for i in range(9):
        frame = store.copy()
        frame[20:50, i * 10:i * 10 + 10] = 0        # a "person" walking across
        frames.append(frame)
    assert (clean_background(frames) == store).all()


def test_clean_background_with_one_or_two_frames_uses_first():
    from crowd_heatmap import clean_background
    a = np.zeros((4, 4, 3), np.uint8)
    b = np.full((4, 4, 3), 9, np.uint8)
    assert (clean_background([a, b]) == a).all()
    with pytest.raises(ValueError):
        clean_background([])


def test_background_sample_plan_spreads_frames_and_respects_memory():
    from crowd_heatmap import background_sample_plan
    hd = 1920 * 1080 * 3
    assert background_sample_plan(7200, hd) == 7200 // 25      # 1 h at 2 fps -> 25 frames
    assert background_sample_plan(7200, 3840 * 2160 * 3) == 7200 // 8   # 4K -> fewer frames
    assert background_sample_plan(3, hd) == 1                  # short clip: every frame


def test_heat_includes_people_the_tracker_leaves_out(tmp_path):
    """Low-confidence people are not tracked, but must still appear in the heatmap and count."""
    sv = pytest.importorskip("supervision")
    import cv2
    from crowd_heatmap import analyze_video

    video = tmp_path / "v.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(20):
        writer.write(np.zeros((120, 160, 3), np.uint8))
    writer.release()

    class FaintPerson:
        threshold = 0.4

        def detect(self, frame):
            return sv.Detections(
                xyxy=np.array([[60, 20, 80, 100]], float),
                confidence=np.array([0.1]),          # below the tracker's limit
                class_id=np.array([1]),
            )

    result = analyze_video(video, FaintPerson(), tmp_path / "out", frame_stride=2, save_video=False)
    assert result.peak_count == 1
    minutes = np.load(tmp_path / "out" / "minutes.npz")
    assert minutes["heat"].sum() > 0


def test_small_people_mode_adds_people_found_in_tiles(monkeypatch):
    sv = pytest.importorskip("supervision")
    from crowd_heatmap import PersonDetector

    _fake_rfdetr(monkeypatch, inference_works=False, cuda=False)

    def predict(self, image, threshold):
        height, width = image.shape[:2]
        if width >= 640:                       # whole frame: person too small to see
            return sv.Detections.empty()
        return sv.Detections(                  # zoomed tile: person found
            xyxy=np.array([[10, 10, 30, 60]], float),
            confidence=np.array([0.8]),
            class_id=np.array([1]),
        )

    monkeypatch.setattr(sys.modules["rfdetr"].RFDETRNano, "predict", predict)
    frame = np.zeros((480, 640, 3), np.uint8)

    assert len(PersonDetector("nano").detect(frame)) == 0
    found = PersonDetector("nano", small_people=True).detect(frame)
    assert len(found) >= 1
    assert np.all(found.xyxy[:, 2] <= 640) and np.all(found.xyxy[:, 3] <= 480)
