"""
VisionBridge - Supermarket Crowd Heatmap (v1)

Finds people in a recorded store video with a general pretrained model
(RF-DETR, Apache-2.0), tracks them (Supervision ByteTrack, MIT) and builds:

- a heatmap of where people stood (blue = quiet, red = crowded)
- a people-count-over-time timeline
- per-zone visitors and average dwell time

Only foot positions and anonymous track numbers are used. No faces, no identities.

This file has no Streamlit code, so it can be tested and reused on its own.
"""

from __future__ import annotations

import contextlib
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np


# ============================================================
# 1. SMALL HELPERS (pure functions, unit tested)
# ============================================================

def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box = where the person stands. Returns (N, 2) int array."""

    if len(xyxy) == 0:
        return np.zeros((0, 2), dtype=int)

    xyxy = np.asarray(xyxy, dtype=float)
    x = (xyxy[:, 0] + xyxy[:, 2]) / 2.0
    y = xyxy[:, 3]

    return np.stack([x, y], axis=1).round().astype(int)


def accumulate_footprints(heat: np.ndarray, xyxy: np.ndarray, weight: float = 1.0) -> None:
    """
    Add each person's floor "footprint" (an ellipse under their feet, as wide as
    their box) to the heat grid. Gives smoother, wider heat than single points,
    and people near the camera (bigger boxes) cover more floor, like in reality.
    """

    height, width = heat.shape

    for x1, y1, x2, y2 in np.asarray(xyxy, dtype=float):

        box_width = max(2.0, x2 - x1)
        cx, cy = (x1 + x2) / 2.0, y2
        ax, ay = int(box_width * 0.6) + 1, int(box_width * 0.25) + 1

        left, right = int(max(0, cx - ax)), int(min(width, cx + ax + 1))
        top, bottom = int(max(0, cy - ay)), int(min(height, cy + ay + 1))

        if left >= right or top >= bottom:
            continue

        patch = np.zeros((bottom - top, right - left), dtype=np.float32)
        cv2.ellipse(
            patch, (int(cx - left), int(cy - top)), (ax, ay),
            0, 0, 360, float(weight), thickness=-1,
        )
        heat[top:bottom, left:right] += patch


HEAT_STYLES = {
    # blur (fraction of frame size), gamma (<1 lifts quiet areas), hide below (0-255), opacity
    # "full" colours the WHOLE picture (empty floor = dark blue), like CCTV heatmaps
    "full": {"blur": 0.12, "gamma": 0.5, "hide_below": 0, "alpha": 0.55},
    "smooth": {"blur": 0.10, "gamma": 0.5, "hide_below": 3, "alpha": 0.6},
    "precise": {"blur": 0.06, "gamma": 1.0, "hide_below": 10, "alpha": 0.55},
}


def render_heatmap(
    heat: np.ndarray,
    background: np.ndarray,
    style: str = "full",
) -> np.ndarray:
    """
    Blur the heat grid, colour it (blue -> red) and blend it over the background frame (BGR).
    style "full" = whole picture coloured, empty floor dark blue (CCTV style),
    style "smooth" = only walked areas coloured,
    style "precise" = only the busiest spots.
    """

    settings = HEAT_STYLES[style]
    height, width = heat.shape

    kernel = int(max(width, height) * settings["blur"]) | 1
    blurred = cv2.GaussianBlur(heat.astype(np.float32), (kernel, kernel), 0)

    if blurred.max() <= 0:
        return background.copy()

    scaled = (blurred / blurred.max()) ** settings["gamma"]
    normalised = (scaled * 255).astype(np.uint8)
    coloured = cv2.applyColorMap(normalised, cv2.COLORMAP_JET)

    alpha = settings["alpha"]
    blended = cv2.addWeighted(background, 1 - alpha, coloured, alpha, 0)

    # Keep the plain store image where nobody went.
    mask = normalised < settings["hide_below"]
    blended[mask] = background[mask]

    return blended


# ============================================================
# 1b. VISITS AND DWELL (where people stop)
# ============================================================

# A person counts as "standing still" when their feet move less than this
# many box-widths per second (a slow browse is ~0.1, walking is ~1).
STILL_SPEED = 0.3


def is_still(previous: np.ndarray, current: np.ndarray, box_width: float, seconds: float) -> bool:
    """True if the person moved slower than STILL_SPEED box-widths per second."""

    if seconds <= 0:
        return False

    distance = float(np.hypot(*(np.asarray(current, float) - np.asarray(previous, float))))

    return distance / max(box_width, 1.0) / seconds < STILL_SPEED


class VisitTracker:
    """
    Per tracked person: when they were first/last seen and how long they stood still.
    Also adds "standing still" time to a dwell-heat grid.
    """

    def __init__(self):
        self.first_seen: dict[int, float] = {}
        self.last_seen: dict[int, float] = {}
        self.still_seconds: dict[int, float] = {}
        self._last_point: dict[int, np.ndarray] = {}

    def update(
        self,
        tracker_ids: np.ndarray,
        xyxy: np.ndarray,
        t: float,
        seconds_per_step: float,
        dwell_heat: np.ndarray,
    ) -> np.ndarray:
        """Returns a True/False array: which people were standing still in this step."""

        points = foot_points(xyxy)
        still_mask = np.zeros(len(points), dtype=bool)

        for row, (track_id, box, point) in enumerate(
            zip(np.asarray(tracker_ids), np.asarray(xyxy, float), points)
        ):

            track_id = int(track_id)
            if track_id == -1:
                continue

            self.first_seen.setdefault(track_id, t)
            self.last_seen[track_id] = t
            self.still_seconds.setdefault(track_id, 0.0)

            previous = self._last_point.get(track_id)
            if previous is not None and is_still(previous, point, box[2] - box[0], seconds_per_step):
                self.still_seconds[track_id] += seconds_per_step
                accumulate_footprints(dwell_heat, box[None, :], weight=seconds_per_step)
                still_mask[row] = True

            self._last_point[track_id] = point

        return still_mask

    def rows(self, seconds_per_step: float) -> list[dict]:

        return [
            {
                "track_id": track_id,
                "first_seen_s": round(self.first_seen[track_id], 2),
                "last_seen_s": round(self.last_seen[track_id], 2),
                "visit_s": round(self.last_seen[track_id] - self.first_seen[track_id] + seconds_per_step, 2),
                "still_s": round(self.still_seconds[track_id], 2),
            }
            for track_id in sorted(self.first_seen)
        ]


def period_seconds(duration_s: float) -> int:
    """Chart period: 1 min for short clips, 10 min up to 2 hours, else 1 hour."""

    if duration_s <= 15 * 60:
        return 60
    if duration_s <= 2 * 3600:
        return 600
    return 3600


def visitors_per_period(visits: list[dict], period_s: int) -> list[dict]:
    """
    New visitors (by the time they were first seen) and their average visit and
    still time, per period. Periods with nobody are included as 0.
    """

    if not visits:
        return []

    last_period = int(max(v["first_seen_s"] for v in visits) // period_s)
    rows = []

    for index in range(last_period + 1):

        group = [v for v in visits if int(v["first_seen_s"] // period_s) == index]
        count = len(group)

        rows.append({
            "period_start_s": index * period_s,
            "visitors": count,
            "avg_visit_s": round(sum(v["visit_s"] for v in group) / count, 1) if count else 0.0,
            "avg_still_s": round(sum(v["still_s"] for v in group) / count, 1) if count else 0.0,
        })

    return rows


class MinuteHeat:
    """
    Small heat grids, one per minute of video, so reports can later combine
    any time range (e.g. 17:00-20:00) without processing the video again.
    """

    GRID_WIDTH = 320

    def __init__(self, width: int, height: int):
        self.scale = min(1.0, self.GRID_WIDTH / width)
        self.shape = (max(1, round(height * self.scale)), max(1, round(width * self.scale)))
        self.heat: dict[int, np.ndarray] = {}
        self.dwell: dict[int, np.ndarray] = {}

    def _grid(self, store: dict, minute: int) -> np.ndarray:
        if minute not in store:
            store[minute] = np.zeros(self.shape, dtype=np.float32)
        return store[minute]

    def add(self, t: float, xyxy: np.ndarray, still: np.ndarray, seconds_per_step: float) -> None:

        minute = int(t // 60)
        heat = self._grid(self.heat, minute)     # create the minute even if empty
        dwell = self._grid(self.dwell, minute)

        if len(xyxy) == 0:
            return

        boxes = np.asarray(xyxy, float) * self.scale
        accumulate_footprints(heat, boxes)

        if np.any(still):
            accumulate_footprints(dwell, boxes[np.asarray(still, bool)], weight=seconds_per_step)

    def add_dwell(self, t: float, xyxy: np.ndarray, seconds_per_step: float) -> None:
        """Adds only dwell heat (people standing still) for the minute containing t."""

        if len(xyxy) == 0:
            return
        dwell = self._grid(self.dwell, int(t // 60))
        boxes = np.asarray(xyxy, float) * self.scale
        accumulate_footprints(dwell, boxes, weight=seconds_per_step)

    def save(self, path: Path) -> None:

        minutes = sorted(self.heat)
        empty = np.zeros((0, *self.shape), dtype=np.float32)

        np.savez_compressed(
            path,
            minutes=np.array(minutes, dtype=np.int32),
            heat=np.stack([self.heat[m] for m in minutes]) if minutes else empty,
            dwell=np.stack([self.dwell[m] for m in minutes]) if minutes else empty,
        )


# ============================================================
# 2. ZONES
# ============================================================

@dataclass
class Zone:
    name: str
    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, points: np.ndarray) -> np.ndarray:
        """Boolean array: which points are inside this rectangle."""

        if len(points) == 0:
            return np.zeros(0, dtype=bool)

        return (
            (points[:, 0] >= self.x1) & (points[:, 0] <= self.x2) &
            (points[:, 1] >= self.y1) & (points[:, 1] <= self.y2)
        )


def parse_zones(text: str, width: int, height: int) -> list[Zone]:
    """
    One zone per line, as percentages of the frame:

        Entrance: 0, 0, 30, 40
        Checkout: 60, 70, 100, 100

    (left, top, right, bottom). Blank lines are ignored.
    Raises ValueError with the bad line if something is wrong.
    """

    zones: list[Zone] = []

    for line_number, raw in enumerate(text.splitlines(), start=1):

        line = raw.strip()

        if not line:
            continue

        if ":" not in line:
            raise ValueError(
                f"Line {line_number}: '{line}' - use 'Name: left, top, right, bottom'"
            )

        name, numbers = line.split(":", 1)
        name = name.strip()

        try:
            values = [float(v) for v in numbers.split(",")]
        except ValueError:
            raise ValueError(f"Line {line_number}: numbers must be like 0, 0, 30, 40")

        if not name or len(values) != 4:
            raise ValueError(
                f"Line {line_number}: need a name and 4 numbers (left, top, right, bottom)"
            )

        left, top, right, bottom = values

        if not (0 <= left < right <= 100 and 0 <= top < bottom <= 100):
            raise ValueError(
                f"Line {line_number}: numbers are percentages 0-100, "
                "and left < right, top < bottom"
            )

        zones.append(Zone(
            name=name,
            x1=int(left / 100 * width),
            y1=int(top / 100 * height),
            x2=int(right / 100 * width),
            y2=int(bottom / 100 * height),
        ))

    names = [z.name for z in zones]

    if len(names) != len(set(names)):
        raise ValueError("Zone names must be different from each other")

    return zones


class ZoneCounter:
    """Counts unique visitors and seconds spent per zone, using tracker IDs."""

    def __init__(self, zones: list[Zone]):
        self.zones = zones
        self.visitors = {z.name: set() for z in zones}
        self.seconds = {z.name: {} for z in zones}

    def update(self, tracker_ids: np.ndarray, points: np.ndarray, seconds_per_step: float) -> None:

        for zone in self.zones:

            inside = zone.contains(points)

            for track_id in np.asarray(tracker_ids)[inside]:
                track_id = int(track_id)
                self.visitors[zone.name].add(track_id)
                spent = self.seconds[zone.name]
                spent[track_id] = spent.get(track_id, 0.0) + seconds_per_step

    def stats(self) -> list[dict]:

        rows = []

        for zone in self.zones:

            per_person = self.seconds[zone.name]
            visitors = len(self.visitors[zone.name])
            total = sum(per_person.values())

            rows.append({
                "zone": zone.name,
                "visitors": visitors,
                "avg_dwell_s": round(total / visitors, 1) if visitors else 0.0,
                "total_person_seconds": round(total, 1),
            })

        return rows


def draw_zones(image: np.ndarray, zones: list[Zone]) -> np.ndarray:
    """Draw zone rectangles and names on a copy of the image (for preview)."""

    out = image.copy()

    for zone in zones:
        cv2.rectangle(out, (zone.x1, zone.y1), (zone.x2, zone.y2), (255, 255, 255), 2)
        cv2.putText(
            out, zone.name, (zone.x1 + 6, zone.y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
        )

    return out


def summarize_timeline(timeline: list[tuple[float, int]]) -> dict:
    """Peak count, when it happened, and average count."""

    if not timeline:
        return {"peak_count": 0, "peak_time_s": 0.0, "avg_count": 0.0}

    peak_time, peak_count = max(timeline, key=lambda item: item[1])
    average = sum(count for _, count in timeline) / len(timeline)

    return {
        "peak_count": int(peak_count),
        "peak_time_s": round(float(peak_time), 1),
        "avg_count": round(average, 1),
    }


# ============================================================
# 3. PERSON DETECTOR (RF-DETR, general pretrained, no training)
# ============================================================

class PersonDetector:
    """
    Wraps a pretrained RF-DETR model and returns only people.
    size: "nano", "small", "medium" or "large" (bigger = more accurate, slower).
    The model weights download automatically the first time.
    """

    def __init__(
        self,
        size: str = "nano",
        threshold: float = 0.4,
        fast: bool = True,
        small_people: bool = False,
    ):

        import rfdetr
        import torch

        # The class list moved between RF-DETR versions; try new place first.
        try:
            from rfdetr.assets.coco_classes import COCO_CLASSES      # v1.9+
        except ImportError:
            try:
                from rfdetr.util.coco_classes import COCO_CLASSES    # older versions
            except ImportError:
                COCO_CLASSES = {1: "person"}

        model_classes = {
            "nano": "RFDETRNano",
            "small": "RFDETRSmall",
            "medium": "RFDETRMedium",
            "large": "RFDETRLarge",
        }

        if size not in model_classes:
            raise ValueError(f"size must be one of {list(model_classes)}")

        self.model = getattr(rfdetr, model_classes[size])()
        self.threshold = threshold
        self.small_people = small_people
        self._predict = self.model.predict

        on_gpu = torch.cuda.is_available()
        self.mode = "GPU" if on_gpu else "CPU (slow - see HEATMAP_GUIDE.md to enable the GPU)"

        if fast and on_gpu:
            self._try_fast_mode(torch)

        person_ids = [cid for cid, name in COCO_CLASSES.items() if name == "person"]
        self.person_class_id = person_ids[0] if person_ids else 1

    def _try_fast_mode(self, torch) -> None:
        """
        Half precision + compiled model on NVIDIA GPUs (2-4x faster).
        Falls back to normal mode if this RF-DETR / PyTorch / GPU can't do it.
        """

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # RF-DETR 1.10+: optimised snapshot
        if hasattr(self.model, "inference"):
            for options, label in [
                ({"compile": True, "dtype": torch.float16}, "GPU, fast (compiled, half precision)"),
                ({"compile": False, "dtype": torch.float16}, "GPU, fast (half precision)"),
            ]:
                try:
                    predictor = self.model.inference(**options)
                    predictor.predict(test_frame, threshold=self.threshold)   # warm-up / check
                    self._predict = predictor.predict
                    self.mode = label
                    return
                except Exception:
                    continue

        # Older RF-DETR versions
        if hasattr(self.model, "optimize_for_inference"):
            try:
                self.model.optimize_for_inference(dtype=torch.float16)
                self.model.predict(test_frame, threshold=self.threshold)
                self.mode = "GPU, fast (optimised)"
            except Exception:
                pass

    def detect(self, frame_bgr: np.ndarray):
        """Returns supervision.Detections containing only people."""

        detections = self._detect_people(frame_bgr)

        if self.small_people:
            detections = self._add_tile_detections(frame_bgr, detections)

        return detections

    def _detect_people(self, image_bgr: np.ndarray):

        image_rgb = image_bgr[:, :, ::-1].copy()
        detections = self._predict(image_rgb, threshold=self.threshold)
        return detections[detections.class_id == self.person_class_id]

    def _add_tile_detections(self, frame_bgr: np.ndarray, full_frame):
        """
        Small people mode (top view / far cameras): also look at the frame in
        overlapping tiles, so small people are seen bigger, then merge the
        results with the whole-frame detections. About 4-6x slower.
        """

        import supervision as sv

        height, width = frame_bgr.shape[:2]
        tile_w = max(320, width // 2 + width // 10)
        tile_h = max(320, height // 2 + height // 10)
        overlap = (min(tile_w // 4, width // 5), min(tile_h // 4, height // 5))

        slicer = sv.InferenceSlicer(
            callback=self._detect_people,
            slice_wh=(tile_w, tile_h),
            overlap_wh=overlap,
            iou_threshold=0.5,
        )
        tiles = slicer(frame_bgr)

        merged = sv.Detections.merge([full_frame, tiles])
        if len(merged) == 0:
            return merged
        return merged.with_nms(threshold=0.5, class_agnostic=True)


# ============================================================
# 4. FULL VIDEO ANALYSIS
# ============================================================

@dataclass
class AnalysisResult:
    output_dir: Path
    duration_s: float
    frames_processed: int
    unique_people: int
    peak_count: int
    peak_time_s: float
    avg_count: float
    timeline: list[tuple[float, int]] = field(default_factory=list)
    zone_rows: list[dict] = field(default_factory=list)
    visit_rows: list[dict] = field(default_factory=list)

    @property
    def heatmap_path(self) -> Path:
        return self.output_dir / "heatmap.png"

    @property
    def video_path(self) -> Path:
        return self.output_dir / "annotated.mp4"

    @property
    def timeline_csv(self) -> Path:
        return self.output_dir / "timeline.csv"

    @property
    def zones_csv(self) -> Path:
        return self.output_dir / "zones.csv"


class _Tracker:
    """
    Gives each person a number that stays the same across frames.
    Uses the `trackers` package (Supervision 0.33+) or the old `sv.ByteTrack`.
    People not confirmed yet get tracker_id -1.
    """

    def __init__(self, frame_rate: float, threshold: float):

        try:
            from trackers import ByteTrackTracker

            self._tracker = ByteTrackTracker(
                frame_rate=frame_rate,
                track_activation_threshold=threshold,
                minimum_consecutive_frames=1,
                # default 0.6 would leave people at 0.4-0.6 confidence untracked
                high_conf_det_threshold=threshold,
            )
            self._update = self._tracker.update

        except ImportError:
            import supervision as sv

            if not hasattr(sv, "ByteTrack"):
                raise ImportError(
                    "Tracker missing. Run:  python -m pip install trackers"
                )

            self._tracker = sv.ByteTrack(frame_rate=max(1, round(frame_rate)))
            self._update = self._tracker.update_with_detections

    def update(self, detections):
        return self._update(detections)


def background_sample_plan(total_steps: int, frame_bytes: int, memory_budget: int = 200_000_000) -> int:
    """
    Every how many analysed frames to keep one for the clean background.
    Keeps 5-25 frames spread over the whole video, within ~200 MB of memory.
    """

    wanted = int(min(25, max(5, memory_budget // max(1, frame_bytes))))
    return max(1, total_steps // wanted)


def clean_background(frames: list[np.ndarray]) -> np.ndarray:
    """
    Store picture without people: for every pixel take the median over frames
    spread across the video. People move, so the empty floor/shelves win.
    """

    if not frames:
        raise ValueError("No frames to build a background from.")
    if len(frames) < 3:
        return frames[0].copy()

    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def stride_for_rate(video_fps: float, frames_per_second: float) -> int:
    """How many frames to skip so we analyse about `frames_per_second` frames per second of video."""

    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be above 0")

    return max(1, round((video_fps or 25) / frames_per_second))


def read_first_frame(video_path: str | Path) -> np.ndarray:
    """First frame of the video (BGR), for previews and zone drawing."""

    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    capture.release()

    if not ok:
        raise ValueError("Could not read the video. Is it a valid mp4/avi/mov file?")

    return frame


def analyze_video(
    video_path: str | Path,
    detector: PersonDetector,
    output_dir: str | Path,
    frame_stride: int = 5,
    zones_text: str = "",
    progress_cb: Optional[Callable[[float], None]] = None,
    save_video: bool = True,
) -> AnalysisResult:
    """
    Process every `frame_stride`-th frame of the video and write:
    heatmap.png, heatmap_precise.png, heatmap_dwell.png, annotated.mp4,
    timeline.csv, zones.csv, visitors.csv into output_dir.
    """

    import supervision as sv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_stride = max(1, int(frame_stride))

    info = sv.VideoInfo.from_video_path(str(video_path))
    fps = info.fps or 25
    seconds_per_step = frame_stride / fps
    total_steps = max(1, (info.total_frames or 1) // frame_stride)

    zones = parse_zones(zones_text, info.width, info.height)
    zone_counter = ZoneCounter(zones)

    heat = np.zeros((info.height, info.width), dtype=np.float32)
    dwell_heat = np.zeros((info.height, info.width), dtype=np.float32)
    visits = VisitTracker()
    minute_heat = MinuteHeat(info.width, info.height)
    timeline: list[tuple[float, int]] = []
    all_ids: set[int] = set()
    background = None
    background_frames: list[np.ndarray] = []
    keep_every = background_sample_plan(total_steps, info.width * info.height * 3)

    tracker = _Tracker(
        frame_rate=fps / frame_stride,
        threshold=getattr(detector, "threshold", 0.4),
    )
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5)

    out_info = sv.VideoInfo(
        width=info.width,
        height=info.height,
        fps=max(1, round(fps / frame_stride)),
    )

    frames = sv.get_video_frames_generator(str(video_path), stride=frame_stride)

    sink_context = (
        sv.VideoSink(str(output_dir / "annotated.mp4"), out_info)
        if save_video else contextlib.nullcontext()
    )

    with sink_context as sink:

        for step, frame in enumerate(frames):

            if background is None:
                background = frame.copy()
            if step % keep_every == 0:
                background_frames.append(frame.copy())

            # Heat and people-count use every detected person, straight from
            # the model. The tracker is only used for IDs (visits, zones, dwell),
            # so a person the tracker hasn't confirmed yet still shows as heat.
            raw = detector.detect(frame)
            raw_boxes = np.asarray(raw.xyxy, dtype=float).reshape(-1, 4)

            accumulate_footprints(heat, raw_boxes)
            t = step * seconds_per_step
            timeline.append((t, len(raw_boxes)))
            minute_heat.add(t, raw_boxes, np.zeros(len(raw_boxes), bool), seconds_per_step)

            detections = tracker.update(raw)
            points = foot_points(detections.xyxy)

            if detections.tracker_id is not None and len(detections):
                ids = np.asarray(detections.tracker_id)
                confirmed = ids != -1
                all_ids.update(int(i) for i in ids[confirmed])
                zone_counter.update(ids[confirmed], points[confirmed], seconds_per_step)
                still = visits.update(ids, detections.xyxy, t, seconds_per_step, dwell_heat)
                minute_heat.add_dwell(t, np.asarray(detections.xyxy)[np.asarray(still, bool)], seconds_per_step)

            if save_video:
                labels = (
                    [f"#{int(i)}" if i != -1 else "" for i in detections.tracker_id]
                    if detections.tracker_id is not None else []
                )
                annotated = draw_zones(frame, zones)
                annotated = box_annotator.annotate(annotated, detections)
                if labels:
                    annotated = label_annotator.annotate(annotated, detections, labels=labels)
                sink.write_frame(annotated)

            if progress_cb:
                progress_cb(min(1.0, (step + 1) / total_steps))

    if background is None:
        raise ValueError("The video has no frames.")

    background = clean_background(background_frames)
    del background_frames

    # heatmap.png         = by people number, whole picture coloured (CCTV style)
    # heatmap_precise.png = by people number, busiest spots only
    # heatmap_dwell.png   = by dwell time (where people stood still)
    for grid, style, name in [
        (heat, "full", "heatmap.png"),
        (heat, "precise", "heatmap_precise.png"),
        (dwell_heat, "full", "heatmap_dwell.png"),
    ]:
        image = draw_zones(render_heatmap(grid, background, style), zones)
        cv2.imwrite(str(output_dir / name), image)

    minute_heat.save(output_dir / "minutes.npz")
    cv2.imwrite(str(output_dir / "background.jpg"), background)

    visit_rows = visits.rows(seconds_per_step)

    with open(output_dir / "visitors.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["track_id", "first_seen_s", "last_seen_s", "visit_s", "still_s"]
        )
        writer.writeheader()
        writer.writerows(visit_rows)

    with open(output_dir / "timeline.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "people"])
        writer.writerows((round(t, 2), c) for t, c in timeline)

    zone_rows = zone_counter.stats()

    with open(output_dir / "zones.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["zone", "visitors", "avg_dwell_s", "total_person_seconds"]
        )
        writer.writeheader()
        writer.writerows(zone_rows)

    summary = summarize_timeline(timeline)

    return AnalysisResult(
        output_dir=output_dir,
        duration_s=round(len(timeline) * seconds_per_step, 1),
        frames_processed=len(timeline),
        unique_people=len(all_ids),
        timeline=timeline,
        zone_rows=zone_rows,
        visit_rows=visit_rows,
        **summary,
    )
