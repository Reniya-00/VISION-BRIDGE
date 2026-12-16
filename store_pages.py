"""
VisionBridge - Store Analytics pages:

- Store Dashboard     : summary of the latest day with data
- Cameras & Uploads   : add cameras, upload + analyse recordings
- Heatmap Report      : pick date, time range and cameras -> combined report + PDF
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path

import cv2
import pandas as pd
import plotly.express as px
import streamlit as st

from crowd_page import (
    WIDE,
    add_camera,
    get_cameras,
    get_reports,
    initialize_store_tables,
    render_recordings,
    render_upload_form,
)
from store_report import Recording, StoreReport, build_report, make_pdf


HEATMAP_KINDS = {
    "By people number": "people",
    "By dwell time (where people stop)": "dwell",
}


# ============================================================
# HELPERS
# ============================================================

def _recordings(get_connection) -> list[Recording]:
    """All analysed recordings that have a camera and a start time."""

    reports = get_reports(get_connection)
    reports = reports[reports["camera_name"].notna() & reports["recording_start"].notna()]

    return [
        Recording(
            camera=row.camera_name,
            start=datetime.fromisoformat(row.recording_start),
            output_dir=Path(row.output_dir),
        )
        for row in reports.itertuples()
        if Path(row.output_dir).exists()
    ]


def _show_store_report(report: StoreReport, kind: str, key: str, columns: int = 2) -> None:
    """Key numbers, heatmap per camera, visitors-per-hour chart and camera table."""

    busiest = report.busiest_hour()

    c1, c2, c3 = st.columns(3)
    c1.metric("Visitors (all cameras)", report.total_visitors)
    c2.metric(
        "Busiest hour",
        f"{busiest:%H:00} - {busiest + timedelta(hours=1):%H:00}" if busiest else "-",
    )
    c3.metric("Cameras", len(report.cameras))

    st.caption(
        "Visitors are added up over cameras: a shopper seen by two cameras counts twice. "
        "For an exact store total, use the entrance camera's number."
    )

    st.subheader("Heatmaps")
    grid = st.columns(columns)

    for index, camera in enumerate(report.cameras):
        image = camera.heatmap_image(kind)
        with grid[index % columns]:
            st.markdown(f"**{camera.camera}** - {camera.visitors} visitors")
            if image is None:
                st.info("No recording for this time range.")
            else:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), **WIDE)

    per_hour = report.visitors_per_hour()
    if not per_hour.empty:
        st.subheader("Visitors per hour")
        fig = px.bar(
            per_hour, x="hour", y="visitors", color="camera",
            labels={"hour": "Hour", "visitors": "Visitors", "camera": "Camera"},
        )
        fig.update_xaxes(dtick=3600000, tickformat="%H:%M")
        st.plotly_chart(fig, key=f"{key}_per_hour", **WIDE)

    st.subheader("Cameras")
    st.dataframe(report.camera_table(), hide_index=True, **WIDE)


# ============================================================
# STORE DASHBOARD
# ============================================================

def render_store_dashboard(get_connection) -> None:

    initialize_store_tables(get_connection)

    st.markdown("## Store Dashboard")

    recordings = _recordings(get_connection)
    if not recordings:
        st.info("No data yet. Go to **Cameras & Uploads** to add a camera and analyse a recording.")
        return

    latest_day = max(r.start for r in recordings).date()
    st.caption(f"Latest day with data: **{latest_day:%A %d %B %Y}**")

    report = build_report(
        recordings,
        datetime.combine(latest_day, time(0, 0)),
        datetime.combine(latest_day + timedelta(days=1), time(0, 0)),
    )
    _show_store_report(report, "people", key="dashboard", columns=3)

    st.caption("For other days, hours or a PDF, open **Heatmap Report**.")


# ============================================================
# CAMERAS & UPLOADS
# ============================================================

def render_cameras_page(get_connection) -> None:

    initialize_store_tables(get_connection)

    st.markdown("## Cameras & Uploads")

    # ---------- cameras ----------
    st.subheader("1. Cameras")
    cameras = get_cameras(get_connection)

    if not cameras.empty:
        st.dataframe(
            cameras.rename(columns={"name": "Camera", "location": "Location", "created_at": "Added"})
            [["Camera", "Location", "Added"]],
            hide_index=True, **WIDE,
        )

    with st.form("add_camera", clear_on_submit=True):
        name_col, location_col = st.columns(2)
        name = name_col.text_input("Camera name", placeholder="e.g. Entrance, Aisle 3, Checkout")
        location = location_col.text_input("Location (optional)", placeholder="e.g. Ground floor, near door")

        if st.form_submit_button("Add camera"):
            if not name.strip():
                st.error("Please enter a camera name.")
            else:
                try:
                    add_camera(get_connection, name, location)
                    st.success(f"Camera '{name.strip()}' added.")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("A camera with this name already exists.")

    # ---------- upload ----------
    st.subheader("2. Upload a recording")
    st.caption(
        "One video per camera. Enter when it was recorded, so reports can combine "
        "cameras by time."
    )
    render_upload_form(get_connection)

    # ---------- recordings ----------
    st.subheader("3. Analysed recordings")
    render_recordings(get_connection)


# ============================================================
# HEATMAP REPORT
# ============================================================

def render_heatmap_report(get_connection) -> None:

    initialize_store_tables(get_connection)

    st.markdown("## Heatmap Report")
    st.caption("Pick a day, a time range and cameras. All matching recordings are combined.")

    recordings = _recordings(get_connection)
    if not recordings:
        st.info("No data yet. Go to **Cameras & Uploads** first.")
        return

    days = sorted({r.start.date() for r in recordings})
    all_cameras = sorted({r.camera for r in recordings})

    day_col, from_col, to_col = st.columns(3)
    day = day_col.date_input("Day", value=days[-1])
    from_time = from_col.time_input("From", value=time(0, 0), step=900)
    to_time = to_col.time_input("To", value=time(23, 45), step=900)

    cameras = st.multiselect("Cameras", all_cameras, default=all_cameras)
    kind_label = st.radio("Heatmap type", list(HEATMAP_KINDS), horizontal=True)
    kind = HEATMAP_KINDS[kind_label]

    start = datetime.combine(day, from_time)
    end = datetime.combine(day, to_time)

    if end <= start:
        st.error("'To' must be later than 'From'.")
        return
    if not cameras:
        st.warning("Choose at least one camera.")
        return

    chosen = [r for r in recordings if r.camera in cameras]
    report = build_report(chosen, start, end)

    if report.total_visitors == 0 and all(c.heat is None for c in report.cameras):
        st.warning(f"No recordings cover {start:%d %b %Y %H:%M} - {end:%H:%M}.")
        st.caption("Days with data: " + ", ".join(f"{d:%d %b}" for d in days))
        return

    _show_store_report(report, kind, key="report")

    store_name = st.text_input("Store name for the PDF", value="Store")
    st.download_button(
        "Download PDF report",
        make_pdf(report, store_name, kind),
        file_name=f"heatmap_report_{start:%Y%m%d_%H%M}-{end:%H%M}.pdf",
        mime="application/pdf",
        type="primary",
    )
