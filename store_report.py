"""
VisionBridge - Store heatmap report.

Combines the saved results of several camera recordings for a chosen
time range (e.g. 15 Dec, 17:00-20:00) into one report, and makes a PDF.

No Streamlit here, so it can be tested on its own.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from crowd_heatmap import render_heatmap
from theme import colors as theme_colors


@dataclass
class Recording:
    """One analysed video: which camera, when it started, where its results are."""
    camera: str
    start: datetime
    output_dir: Path


@dataclass
class CameraSummary:
    camera: str
    heat: np.ndarray | None          # summed people-number heat (small grid)
    dwell: np.ndarray | None         # summed dwell heat (small grid)
    background: np.ndarray | None    # store picture from this camera (BGR)
    visits: pd.DataFrame             # one row per person, with clock times
    timeline: pd.DataFrame           # people in view over time, with clock times

    @property
    def visitors(self) -> int:
        return len(self.visits)

    @property
    def avg_visit_s(self) -> float:
        return float(self.visits["visit_s"].mean()) if self.visitors else 0.0

    @property
    def avg_still_s(self) -> float:
        return float(self.visits["still_s"].mean()) if self.visitors else 0.0

    @property
    def peak_people(self) -> int:
        return int(self.timeline["people"].max()) if len(self.timeline) else 0

    def heatmap_image(self, kind: str = "people") -> np.ndarray | None:
        """Heatmap (BGR) drawn over this camera's picture. kind: 'people' or 'dwell'."""

        grid = self.heat if kind == "people" else self.dwell
        if grid is None or self.background is None:
            return None

        height, width = self.background.shape[:2]
        big = cv2.resize(grid, (width, height), interpolation=cv2.INTER_LINEAR)
        return render_heatmap(big, self.background, "smooth")


@dataclass
class StoreReport:
    start: datetime
    end: datetime
    cameras: list[CameraSummary] = field(default_factory=list)

    @property
    def total_visitors(self) -> int:
        return sum(c.visitors for c in self.cameras)

    def visitors_per_hour(self) -> pd.DataFrame:
        """Rows: hour, camera, visitors (people first seen in that hour)."""

        frames = [
            pd.DataFrame({
                "hour": c.visits["first_seen"].dt.floor("h"),
                "camera": c.camera,
            })
            for c in self.cameras if c.visitors
        ]
        if not frames:
            return pd.DataFrame(columns=["hour", "camera", "visitors"])

        table = pd.concat(frames).groupby(["hour", "camera"]).size()
        return table.rename("visitors").reset_index()

    def busiest_hour(self) -> datetime | None:
        per_hour = self.visitors_per_hour()
        if per_hour.empty:
            return None
        totals = per_hour.groupby("hour")["visitors"].sum()
        return totals.idxmax().to_pydatetime()

    def camera_table(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "Camera": c.camera,
                "Visitors": c.visitors,
                "Peak people at once": c.peak_people,
                "Avg visit (s)": round(c.avg_visit_s, 1),
                "Avg standing still (s)": round(c.avg_still_s, 1),
            }
            for c in self.cameras
        ])


# ============================================================
# COMBINING
# ============================================================

def minutes_in_range(
    recording_start: datetime,
    minutes: np.ndarray,
    range_start: datetime,
    range_end: datetime,
) -> np.ndarray:
    """Which saved minutes (0 = first minute of the video) overlap [range_start, range_end)."""

    minute_starts = [recording_start + timedelta(minutes=int(m)) for m in minutes]
    return np.array(
        [s < range_end and s + timedelta(minutes=1) > range_start for s in minute_starts],
        dtype=bool,
    )


def _load_camera_part(recording: Recording, range_start: datetime, range_end: datetime) -> dict:
    """Heat, visits and timeline of one recording, cut to the time range."""

    folder = Path(recording.output_dir)
    part = {"heat": None, "dwell": None, "background": None}

    minutes_file = folder / "minutes.npz"
    if minutes_file.exists():
        saved = np.load(minutes_file)
        chosen = minutes_in_range(recording.start, saved["minutes"], range_start, range_end)
        if chosen.any():
            part["heat"] = saved["heat"][chosen].sum(axis=0)
            part["dwell"] = saved["dwell"][chosen].sum(axis=0)

    background_file = folder / "background.jpg"
    if background_file.exists():
        part["background"] = cv2.imread(str(background_file))

    visits_file = folder / "visitors.csv"
    visits = pd.read_csv(visits_file) if visits_file.exists() else pd.DataFrame(
        columns=["track_id", "first_seen_s", "last_seen_s", "visit_s", "still_s"]
    )
    visits["first_seen"] = recording.start + pd.to_timedelta(visits["first_seen_s"], unit="s")
    part["visits"] = visits[(visits["first_seen"] >= range_start) & (visits["first_seen"] < range_end)]

    timeline_file = folder / "timeline.csv"
    timeline = pd.read_csv(timeline_file) if timeline_file.exists() else pd.DataFrame(
        columns=["time_s", "people"]
    )
    timeline["time"] = recording.start + pd.to_timedelta(timeline["time_s"], unit="s")
    part["timeline"] = timeline[(timeline["time"] >= range_start) & (timeline["time"] < range_end)]

    return part


def _add(a: np.ndarray | None, b: np.ndarray | None) -> np.ndarray | None:
    if a is None:
        return b
    if b is None:
        return a
    if a.shape != b.shape:            # camera resolution changed between recordings
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return a + b


def build_report(recordings: list[Recording], range_start: datetime, range_end: datetime) -> StoreReport:
    """Combine all recordings that overlap the time range, grouped by camera."""

    if range_end <= range_start:
        raise ValueError("The end time must be after the start time.")

    report = StoreReport(start=range_start, end=range_end)

    for camera in sorted({r.camera for r in recordings}):

        heat = dwell = background = None
        visits, timelines = [], []

        for recording in sorted((r for r in recordings if r.camera == camera), key=lambda r: r.start):
            part = _load_camera_part(recording, range_start, range_end)
            heat = _add(heat, part["heat"])
            dwell = _add(dwell, part["dwell"])
            background = part["background"] if part["background"] is not None else background
            visits.append(part["visits"])
            timelines.append(part["timeline"])

        report.cameras.append(CameraSummary(
            camera=camera,
            heat=heat,
            dwell=dwell,
            background=background,
            visits=pd.concat(visits, ignore_index=True),
            timeline=pd.concat(timelines, ignore_index=True),
        ))

    return report


# ============================================================
# PDF
# ============================================================

def make_pdf(report: StoreReport, store_name: str = "Store", kind: str = "people") -> bytes:
    """A printable report: summary + hourly chart on page 1, one page per camera heatmap."""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    buffer = io.BytesIO()
    period = f'{report.start:%d %b %Y, %H:%M} - {report.end:%H:%M}'
    kind_label = "people number" if kind == "people" else "dwell time"

    with PdfPages(buffer) as pdf:

        # ---------- page 1: summary ----------
        fig = plt.figure(figsize=(8.27, 11.69))          # A4
        fig.text(0.08, 0.95, f"{store_name} - Crowd Heatmap Report", fontsize=18, weight="bold",
                 color=theme_colors()["heading"])
        fig.text(0.08, 0.92, period, fontsize=11, color="#555555")

        busiest = report.busiest_hour()
        lines = [
            f"Cameras: {len(report.cameras)}",
            f"Visitors (sum over cameras): {report.total_visitors}",
            f"Busiest hour: {busiest:%H:00} - {busiest + timedelta(hours=1):%H:00}" if busiest else "Busiest hour: -",
        ]
        for i, line in enumerate(lines):
            fig.text(0.08, 0.87 - i * 0.025, line, fontsize=11)

        per_hour = report.visitors_per_hour()
        ax = fig.add_axes([0.1, 0.5, 0.82, 0.25])
        if not per_hour.empty:
            pivot = per_hour.pivot_table(index="hour", columns="camera", values="visitors", fill_value=0)
            pivot.index = [h.strftime("%H:%M") for h in pivot.index]
            palette = theme_colors()["chart"]
            pivot.plot(
                kind="bar", stacked=True, ax=ax, rot=0,
                color=[palette[i % len(palette)] for i in range(len(pivot.columns))],
            )
            ax.legend(fontsize=8)
        ax.set_title("Visitors per hour")
        ax.set_ylabel("Visitors")

        table = report.camera_table()
        if not table.empty:
            tax = fig.add_axes([0.08, 0.08, 0.84, 0.33])
            tax.axis("off")
            drawn = tax.table(cellText=table.values, colLabels=table.columns, loc="upper center")
            drawn.auto_set_font_size(False)
            drawn.set_fontsize(8)
            drawn.scale(1, 1.6)

        fig.text(0.08, 0.03, "VisionBridge - only positions are used, no faces are stored.", fontsize=8, color="#888888")
        pdf.savefig(fig)
        plt.close(fig)

        # ---------- one page per camera ----------
        for camera in report.cameras:
            image = camera.heatmap_image(kind)
            fig = plt.figure(figsize=(11.69, 8.27))      # A4 landscape
            fig.text(0.05, 0.94, f"{camera.camera} - heatmap by {kind_label}", fontsize=16, weight="bold")
            fig.text(0.05, 0.90, f"{period}   |   visitors: {camera.visitors}   |   "
                     f"avg visit: {camera.avg_visit_s:.0f} s", fontsize=10, color="#555555")
            ax = fig.add_axes([0.05, 0.08, 0.9, 0.78])
            ax.axis("off")
            if image is not None:
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                ax.text(0.5, 0.5, "No data in this time range", ha="center", fontsize=14)
            pdf.savefig(fig)
            plt.close(fig)

    return buffer.getvalue()
