"""
VisionBridge - camera recordings: database, upload + analysis form,
and the result view of a single recording. Used by store_pages.py.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from crowd_heatmap import (
    PersonDetector,
    analyze_video,
    draw_zones,
    parse_zones,
    period_seconds,
    read_first_frame,
    stride_for_rate,
    visitors_per_period,
)


# Full-width option: new Streamlit uses width="stretch", older uses use_container_width.
_major, _minor = (int(x) for x in st.__version__.split(".")[:2])
WIDE = {"width": "stretch"} if (_major, _minor) >= (1, 46) else {"use_container_width": True}

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports" / "crowd"

ZONE_EXAMPLE = """Entrance: 0, 0, 30, 40
Checkout: 60, 70, 100, 100"""


# ============================================================
# DATABASE
# ============================================================

def initialize_store_tables(get_connection) -> None:
    """Cameras + analysed recordings. Safe to call every time (adds missing columns)."""

    conn = get_connection()

    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS cameras (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                location TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS crowd_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                video_name TEXT NOT NULL,
                duration_s REAL,
                frames_processed INTEGER,
                unique_people INTEGER,
                peak_count INTEGER,
                peak_time_s REAL,
                avg_count REAL,
                output_dir TEXT NOT NULL
            )
        """)

        existing = {row[1] for row in conn.execute("PRAGMA table_info(crowd_reports)")}
        if "camera_id" not in existing:
            conn.execute("ALTER TABLE crowd_reports ADD COLUMN camera_id INTEGER")
        if "recording_start" not in existing:
            conn.execute("ALTER TABLE crowd_reports ADD COLUMN recording_start TEXT")

        conn.commit()

    finally:
        conn.close()


def add_camera(get_connection, name: str, location: str) -> None:

    conn = get_connection()

    try:
        conn.execute(
            "INSERT INTO cameras (name, location, created_at) VALUES (?, ?, ?)",
            (name.strip(), location.strip(), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )
        conn.commit()

    finally:
        conn.close()


def get_cameras(get_connection) -> pd.DataFrame:

    conn = get_connection()

    try:
        return pd.read_sql_query("SELECT * FROM cameras ORDER BY name", conn)

    finally:
        conn.close()


def save_report(
    get_connection,
    video_name: str,
    result,
    camera_id: int | None = None,
    recording_start: datetime | None = None,
) -> int:

    conn = get_connection()

    try:
        cursor = conn.execute(
            """
            INSERT INTO crowd_reports (
                created_at, video_name, duration_s, frames_processed,
                unique_people, peak_count, peak_time_s, avg_count, output_dir,
                camera_id, recording_start
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                video_name,
                result.duration_s,
                result.frames_processed,
                result.unique_people,
                result.peak_count,
                result.peak_time_s,
                result.avg_count,
                str(result.output_dir),
                camera_id,
                recording_start.isoformat() if recording_start else None,
            ),
        )
        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def get_reports(get_connection) -> pd.DataFrame:
    """All analysed recordings, newest first, with their camera name."""

    conn = get_connection()

    try:
        return pd.read_sql_query(
            """
            SELECT r.*, c.name AS camera_name
            FROM crowd_reports r
            LEFT JOIN cameras c ON r.camera_id = c.id
            ORDER BY COALESCE(r.recording_start, r.created_at) DESC
            """,
            conn,
        )

    finally:
        conn.close()


# ============================================================
# MODEL (loaded once, kept in memory)
# ============================================================

@st.cache_resource(show_spinner="Loading person detection model (first time downloads it)...")
def load_detector(size: str, threshold: float, small_people: bool = False) -> PersonDetector:
    return PersonDetector(size=size, threshold=threshold, small_people=small_people)


# ============================================================
# SHOW ONE REPORT
# ============================================================

HEATMAP_TYPES = {
    "By people number": (
        "heatmap.png",
        "Where people were most often. Blue = few, red = many.",
    ),
    "By dwell time": (
        "heatmap_dwell.png",
        "Where people STOPPED (browsing, queuing). Blue = short stops, red = long stops.",
    ),
    "Busiest spots only": (
        "heatmap_precise.png",
        "Only the most crowded spots.",
    ),
}


def _load_start(output_dir: Path) -> datetime | None:
    """Clock time when the recording started, if the user gave one."""

    meta_file = output_dir / "meta.json"
    if not meta_file.exists():
        return None

    value = json.loads(meta_file.read_text()).get("recording_start")
    return datetime.fromisoformat(value) if value else None


def _time_axis(seconds: pd.Series, start: datetime | None):
    """Seconds -> real clock times when the start is known."""

    if start is None:
        return seconds, "Time into video (seconds)"
    return start + pd.to_timedelta(seconds, unit="s"), "Time"


def _format_time(seconds: float, start: datetime | None) -> str:
    if start is None:
        return f"{seconds:.0f} s"
    return (start + timedelta(seconds=float(seconds))).strftime("%H:%M")


def show_report(output_dir: Path, summary: dict, key: str) -> None:

    output_dir = Path(output_dir)
    start = _load_start(output_dir)

    visits_file = output_dir / "visitors.csv"
    visits = pd.read_csv(visits_file) if visits_file.exists() else pd.DataFrame()

    # ---------------- KEY NUMBERS ----------------
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Peak people", summary["peak_count"])
    c2.metric("Busiest moment", _format_time(summary["peak_time_s"], start))
    c3.metric("Average people", summary["avg_count"])
    c4.metric("Visitors", summary["unique_people"])
    if not visits.empty:
        c5.metric("Avg visit time", f'{visits["visit_s"].mean():.0f} s')

    st.caption(
        "Visitors is an estimate: if someone is hidden and reappears, "
        "they can be counted again."
    )

    # ---------------- HEATMAP ----------------
    available = {
        name: info for name, info in HEATMAP_TYPES.items()
        if (output_dir / info[0]).exists()
    }

    if available:
        st.subheader("Heatmap")

        choice = st.radio("Show", list(available), horizontal=True, key=f"{key}_map")
        file_name, caption = available[choice]
        heatmap_file = output_dir / file_name

        st.image(str(heatmap_file), caption=caption, **WIDE)
        st.download_button(
            "Download heatmap image",
            heatmap_file.read_bytes(),
            file_name=file_name,
            mime="image/png",
            key=f"{key}_heatmap_png",
        )

    # ---------------- PEOPLE OVER TIME ----------------
    timeline_file = output_dir / "timeline.csv"
    if timeline_file.exists():
        timeline = pd.read_csv(timeline_file)
        x, x_label = _time_axis(timeline["time_s"], start)
        st.subheader("People in view over time")
        fig = px.line(x=x, y=timeline["people"], labels={"x": x_label, "y": "People"})
        st.plotly_chart(fig, **WIDE, key=f"{key}_timeline")

    # ---------------- VISITORS PER PERIOD ----------------
    if not visits.empty:

        duration = float(visits["last_seen_s"].max())
        period = period_seconds(duration)
        rows = pd.DataFrame(visitors_per_period(visits.to_dict("records"), period))
        x, x_label = _time_axis(rows["period_start_s"], start)
        period_label = {60: "minute", 600: "10 minutes", 3600: "hour"}[period]

        st.subheader(f"Visitors per {period_label}")
        by_number, by_dwell = st.tabs(["By people number", "By dwell time"])

        with by_number:
            fig = px.bar(x=x, y=rows["visitors"], labels={"x": x_label, "y": "New visitors"})
            st.plotly_chart(fig, **WIDE, key=f"{key}_visitors")

        with by_dwell:
            fig = px.bar(
                x=x, y=rows["avg_still_s"],
                labels={"x": x_label, "y": "Avg seconds standing still"},
            )
            st.plotly_chart(fig, **WIDE, key=f"{key}_dwell")

        if start is None:
            st.caption("Tip: enter when the video was recorded to see real clock times.")

    # ---------------- ZONES ----------------
    zones_file = output_dir / "zones.csv"
    if zones_file.exists():
        zones = pd.read_csv(zones_file)
        if not zones.empty:
            st.subheader("Zones")
            st.dataframe(
                zones.rename(columns={
                    "zone": "Zone",
                    "visitors": "Visitors",
                    "avg_dwell_s": "Avg time spent (s)",
                    "total_person_seconds": "Total person-seconds",
                }),
                **WIDE,
                hide_index=True,
            )

    # ---------------- DOWNLOADS ----------------
    downloads = [
        ("zones.csv", "Zones CSV", "text/csv"),
        ("visitors.csv", "Visitors CSV", "text/csv"),
        ("annotated.mp4", "Annotated video", "video/mp4"),
    ]
    columns = st.columns(len(downloads))

    for column, (file_name, label, mime) in zip(columns, downloads):
        path = output_dir / file_name
        if path.exists():
            column.download_button(
                f"Download {label}",
                path.read_bytes(),
                file_name=file_name,
                mime=mime,
                key=f"{key}_{file_name}",
            )


# ============================================================
# PAGE
# ============================================================

def render_upload_form(get_connection) -> None:
    """Upload one camera's recording and analyse it."""

    cameras = get_cameras(get_connection)

    if cameras.empty:
        st.info("Add a camera first (above).")
        return

    cam_col, day_col, time_col = st.columns(3)
    camera_name = cam_col.selectbox("Camera", cameras["name"].tolist())
    day = day_col.date_input("Recording date")
    clock = time_col.time_input("Recording start time", step=60)
    recording_start = datetime.combine(day, clock)
    camera_id = int(cameras.loc[cameras["name"] == camera_name, "id"].iloc[0])

    uploaded = st.file_uploader("Recording from this camera", type=["mp4", "avi", "mov", "mkv"])

    col1, col2, col3 = st.columns(3)
    rate = col1.select_slider(
        "Frames to check per second of video", [0.5, 1, 2, 3, 5, 10], value=2,
        help="Lower = faster. 1-2 is enough for heatmaps. Use 3-5 for more exact visitor counts.",
    )
    threshold = col2.slider(
        "Detection confidence", 0.1, 0.9, 0.4, 0.05,
        help="Lower finds more people but may add false boxes.",
    )
    size = col3.selectbox(
        "Model size", ["nano", "small", "medium", "large"], index=0,
        help="nano = fastest. Bigger = more accurate but slower.",
    )

    small_people = st.checkbox(
        "Small people mode - for top-view or far-away cameras (about 4-6x slower)",
        value=False,
        help="Also checks the frame in zoomed-in tiles so small people are found.",
    )
    save_video = st.checkbox(
        "Also make an annotated video with boxes (slower)", value=False,
    )

    zones_text = st.text_area(
        "Zones (optional) - one per line: Name: left, top, right, bottom (in % of the frame)",
        placeholder=ZONE_EXAMPLE,
        height=110,
    )

    if uploaded is None:
        st.info("Upload a video to start.")
        return

    suffix = Path(uploaded.name).suffix or ".mp4"
    temp_video = Path(tempfile.gettempdir()) / f"visionbridge_upload{suffix}"
    temp_video.write_bytes(uploaded.getbuffer())

    try:
        first_frame = read_first_frame(temp_video)
    except ValueError as error:
        st.error(str(error))
        return

    height, width = first_frame.shape[:2]

    try:
        zones = parse_zones(zones_text, width, height)
    except ValueError as error:
        st.error(f"Zones: {error}")
        return

    st.image(
        cv2.cvtColor(draw_zones(first_frame, zones), cv2.COLOR_BGR2RGB),
        caption="First frame (zones shown in white)",
        **WIDE,
    )

    if st.button("Analyse recording", type="primary"):

        detector = load_detector(size, threshold, small_people)
        st.caption(f"Running on: {detector.mode}")

        capture = cv2.VideoCapture(str(temp_video))
        video_fps = capture.get(cv2.CAP_PROP_FPS) or 25
        capture.release()

        run_dir = REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        progress = st.progress(0.0, text="Analysing video...")
        started = time.time()

        def show_progress(fraction: float) -> None:
            elapsed = time.time() - started
            if fraction > 0.02:
                left = elapsed / fraction - elapsed
                text = f"Analysing video... {fraction:.0%} - about {left / 60:.1f} min left"
            else:
                text = f"Analysing video... {fraction:.0%}"
            progress.progress(fraction, text=text)

        try:
            result = analyze_video(
                temp_video,
                detector,
                run_dir,
                frame_stride=stride_for_rate(video_fps, rate),
                zones_text=zones_text,
                progress_cb=show_progress,
                save_video=save_video,
            )
        except Exception as error:
            progress.empty()
            st.error(f"Analysis failed: {error}")
            return

        progress.empty()

        (result.output_dir / "meta.json").write_text(json.dumps({
            "recording_start": recording_start.isoformat(),
            "video_name": uploaded.name,
            "camera": camera_name,
        }))

        save_report(get_connection, uploaded.name, result, camera_id, recording_start)
        st.success(
            f"Done: {result.frames_processed} frames analysed "
            f"in {(time.time() - started) / 60:.1f} min."
        )

        show_report(result.output_dir, {
            "peak_count": result.peak_count,
            "peak_time_s": result.peak_time_s,
            "avg_count": result.avg_count,
            "unique_people": result.unique_people,
        }, key="new")


def render_recordings(get_connection) -> None:
    """List of analysed recordings; open one to see its own results."""

    reports = get_reports(get_connection)

    if reports.empty:
        st.info("No recordings analysed yet.")
        return

    view = pd.DataFrame({
        "Camera": reports["camera_name"].fillna("(no camera)"),
        "Recorded": reports["recording_start"].fillna("unknown"),
        "Length (min)": (reports["duration_s"] / 60).round(1),
        "Visitors": reports["unique_people"],
        "Peak people": reports["peak_count"],
        "File": reports["video_name"],
    })
    st.dataframe(view, hide_index=True, **WIDE)

    labels = [
        f'#{row.id} - {row.camera_name or "(no camera)"} - {row.recording_start or row.created_at}'
        for row in reports.itertuples()
    ]
    choice = st.selectbox("Open a recording", labels)
    row = reports.iloc[labels.index(choice)]

    if not Path(row["output_dir"]).exists():
        st.warning("The files for this recording were deleted.")
        return

    show_report(row["output_dir"], row.to_dict(), key=f"recording_{row['id']}")
