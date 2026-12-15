"""
VisionBridge - "Crowd Heatmap" dashboard page.

Called from app.py:  render_crowd_heatmap_page(get_connection)
"""

from __future__ import annotations

import tempfile
from datetime import datetime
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
    read_first_frame,
)


BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports" / "crowd"

ZONE_EXAMPLE = """Entrance: 0, 0, 30, 40
Checkout: 60, 70, 100, 100"""


# ============================================================
# DATABASE
# ============================================================

def initialize_crowd_reports_table(get_connection) -> None:

    conn = get_connection()

    try:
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
        conn.commit()

    finally:
        conn.close()


def save_report(get_connection, video_name: str, result) -> int:

    conn = get_connection()

    try:
        cursor = conn.execute(
            """
            INSERT INTO crowd_reports (
                created_at, video_name, duration_s, frames_processed,
                unique_people, peak_count, peak_time_s, avg_count, output_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        conn.commit()
        return cursor.lastrowid

    finally:
        conn.close()


def get_reports(get_connection) -> pd.DataFrame:

    conn = get_connection()

    try:
        return pd.read_sql_query(
            "SELECT * FROM crowd_reports ORDER BY id DESC",
            conn,
        )

    finally:
        conn.close()


# ============================================================
# MODEL (loaded once, kept in memory)
# ============================================================

@st.cache_resource(show_spinner="Loading person detection model (first time downloads it)...")
def load_detector(size: str, threshold: float) -> PersonDetector:
    return PersonDetector(size=size, threshold=threshold)


# ============================================================
# SHOW ONE REPORT
# ============================================================

def show_report(output_dir: Path, summary: dict, key: str) -> None:

    output_dir = Path(output_dir)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Peak people", summary["peak_count"])
    c2.metric("Peak at", f'{summary["peak_time_s"]:.0f} s')
    c3.metric("Average people", summary["avg_count"])
    c4.metric("Different people seen", summary["unique_people"])

    st.caption(
        "\"Different people seen\" is an estimate: if someone is hidden and "
        "reappears, they can be counted again."
    )

    heatmap_file = output_dir / "heatmap.png"
    if heatmap_file.exists():
        st.subheader("Heatmap")

        precise_file = output_dir / "heatmap_precise.png"
        if precise_file.exists():
            style = st.radio(
                "Style",
                ["Smooth (CCTV style)", "Busiest spots only"],
                horizontal=True,
                key=f"{key}_style",
            )
            if style == "Busiest spots only":
                heatmap_file = precise_file

        st.image(str(heatmap_file), caption="Blue = quiet, red = crowded", use_container_width=True)
        st.download_button(
            "Download heatmap image",
            heatmap_file.read_bytes(),
            file_name=heatmap_file.name,
            mime="image/png",
            key=f"{key}_heatmap_png",
        )

    timeline_file = output_dir / "timeline.csv"
    if timeline_file.exists():
        timeline = pd.read_csv(timeline_file)
        st.subheader("People over time")
        fig = px.line(timeline, x="time_s", y="people", labels={"time_s": "Time (seconds)", "people": "People"})
        st.plotly_chart(fig, use_container_width=True)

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
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download zones CSV",
                zones_file.read_bytes(),
                file_name="zones.csv",
                mime="text/csv",
                key=f"{key}_zones_csv",
            )

    video_file = output_dir / "annotated.mp4"
    if video_file.exists():
        st.download_button(
            "Download annotated video",
            video_file.read_bytes(),
            file_name="annotated.mp4",
            mime="video/mp4",
            key=f"{key}_video",
        )


# ============================================================
# PAGE
# ============================================================

def render_crowd_heatmap_page(get_connection) -> None:

    initialize_crowd_reports_table(get_connection)

    st.markdown("## Crowd Heatmap")
    st.caption(
        "Upload a store CCTV video to see where customers crowd and when it is busiest. "
        "Only positions are used, no faces are stored."
    )

    new_tab, history_tab = st.tabs(["New analysis", "Past reports"])

    with new_tab:
        _render_new_analysis(get_connection)

    with history_tab:
        _render_history(get_connection)


def _render_new_analysis(get_connection) -> None:

    uploaded = st.file_uploader("Store video", type=["mp4", "avi", "mov", "mkv"])

    col1, col2, col3 = st.columns(3)
    stride = col1.slider(
        "Check every Nth frame", 1, 30, 5,
        help="Higher = faster, but less detail.",
    )
    threshold = col2.slider(
        "Detection confidence", 0.1, 0.9, 0.4, 0.05,
        help="Lower finds more people but may add false boxes.",
    )
    size = col3.selectbox(
        "Model size", ["nano", "small", "medium", "large"], index=1,
        help="Bigger = more accurate, slower. 4 GB GPU (e.g. GTX 1650): nano or small.",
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
        use_container_width=True,
    )

    if st.button("Generate heatmap", type="primary"):

        detector = load_detector(size, threshold)

        run_dir = REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
        progress = st.progress(0.0, text="Analysing video...")

        try:
            result = analyze_video(
                temp_video,
                detector,
                run_dir,
                frame_stride=stride,
                zones_text=zones_text,
                progress_cb=lambda p: progress.progress(p, text=f"Analysing video... {p:.0%}"),
            )
        except Exception as error:
            progress.empty()
            st.error(f"Analysis failed: {error}")
            return

        progress.empty()
        save_report(get_connection, uploaded.name, result)
        st.success(f"Done: {result.frames_processed} frames analysed.")

        show_report(result.output_dir, {
            "peak_count": result.peak_count,
            "peak_time_s": result.peak_time_s,
            "avg_count": result.avg_count,
            "unique_people": result.unique_people,
        }, key="new")


def _render_history(get_connection) -> None:

    reports = get_reports(get_connection)

    if reports.empty:
        st.info("No reports yet.")
        return

    labels = [
        f'#{row.id} - {row.video_name} - {row.created_at}'
        for row in reports.itertuples()
    ]
    choice = st.selectbox("Choose a report", labels)
    row = reports.iloc[labels.index(choice)]

    if not Path(row["output_dir"]).exists():
        st.warning("The files for this report were deleted.")
        return

    show_report(row["output_dir"], row.to_dict(), key=f"history_{row['id']}")
