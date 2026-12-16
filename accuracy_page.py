"""
Vision Bridge - "Accuracy Check" page.

Tab 1: upload a store video, type the real number of people in sample frames,
       get the model's count accuracy.
Tab 2: upload a labelled dataset (YOLO zip, e.g. a Roboflow export),
       get precision / recall / F1.
"""

from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from accuracy_check import (
    IMAGE_TYPES,
    count_metrics,
    explain_bias,
    sample_frames,
    score_yolo_folder,
    verdict,
)
from crowd_page import WIDE, load_detector


def _model_settings(key: str):

    col1, col2, col3 = st.columns(3)
    size = col1.selectbox("Model size", ["nano", "small", "medium", "large"], index=0, key=f"{key}_size")
    threshold = col2.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05, key=f"{key}_conf")
    small_people = col3.checkbox("Small people mode", value=False, key=f"{key}_small",
                                 help="For top-view or far-away cameras (slower).")
    return size, threshold, small_people


def _draw_boxes(frame, boxes):

    image = frame.copy()
    thickness = max(2, frame.shape[1] // 400)
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(image, (x1, y1), (x2, y2), (237, 58, 124), thickness)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _show_count_result(metrics: dict) -> None:

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Count accuracy", f"{metrics['count_accuracy_pct']}%")
    c2.metric("Frames exactly right", f"{metrics['exact_pct']}%")
    c3.metric("Within 1 person", f"{metrics['within_one_pct']}%")
    c4.metric("Avg. error per frame", metrics["mean_error"])

    st.info(f"**{verdict(metrics['count_accuracy_pct'])}**  \n{explain_bias(metrics['bias'])}")
    st.caption(
        f"{metrics['frames']} frames checked - real people: {metrics['true_people']}, "
        f"model counted: {metrics['model_people']}."
    )


# ============================================================
# TAB 1: COUNT CHECK FROM A VIDEO
# ============================================================

def _count_check() -> None:

    st.write(
        "1. Upload a video from the store camera.  \n"
        "2. The model counts people in sample frames.  \n"
        "3. You type the **real** number of people in each frame.  \n"
        "4. Click **Calculate accuracy**."
    )

    uploaded = st.file_uploader("Store video", type=["mp4", "avi", "mov", "mkv"], key="acc_video")
    frames_wanted = st.slider("Number of sample frames", 5, 50, 20, key="acc_frames")
    size, threshold, small_people = _model_settings("acc")

    if uploaded is not None and st.button("Run model on sample frames", type="primary"):

        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded.name).suffix) as handle:
            handle.write(uploaded.getbuffer())
            video_path = handle.name

        detector = load_detector(size, threshold, small_people)
        frames = sample_frames(video_path, frames_wanted)
        progress = st.progress(0.0, text="Checking frames...")

        samples = []
        for number, (index, seconds, frame) in enumerate(frames, 1):
            boxes = detector.detect(frame).xyxy
            samples.append({
                "frame": index,
                "time_s": round(seconds, 1),
                "model_count": len(boxes),
                "image": _draw_boxes(frame, boxes),
            })
            progress.progress(number / len(frames), text=f"Checked {number}/{len(frames)} frames")

        Path(video_path).unlink(missing_ok=True)
        st.session_state["acc_samples"] = samples
        st.session_state["acc_settings"] = f"{size}, confidence {threshold}" + (", small people" if small_people else "")

    samples = st.session_state.get("acc_samples")
    if not samples:
        return

    st.subheader("Type the real number of people in each frame")
    st.caption(f"Settings: {st.session_state.get('acc_settings')}. Pink boxes = what the model found. "
               "Leave a frame empty to skip it.")

    columns = st.columns(2)
    for i, sample in enumerate(samples):
        with columns[i % 2]:
            st.image(sample["image"], caption=f"{sample['time_s']} s - model counted {sample['model_count']}", **WIDE)
            st.number_input("Real people in this frame", min_value=0, step=1, value=None,
                            key=f"acc_true_{sample['frame']}")

    if not st.button("Calculate accuracy", type="primary"):
        return

    rows = []
    for sample in samples:
        true = st.session_state.get(f"acc_true_{sample['frame']}")
        if true is None:
            continue
        rows.append({
            "time_s": sample["time_s"],
            "real_people": int(true),
            "model_count": sample["model_count"],
            "difference": sample["model_count"] - int(true),
        })

    if not rows:
        st.warning("Type the real number of people for at least one frame.")
        return

    metrics = count_metrics([r["real_people"] for r in rows], [r["model_count"] for r in rows])
    _show_count_result(metrics)

    table = pd.DataFrame(rows)
    st.bar_chart(table.set_index("time_s")[["real_people", "model_count"]])
    st.dataframe(table, hide_index=True, **WIDE)
    st.download_button("Download results (CSV)", table.to_csv(index=False), "accuracy_results.csv",
                       "text/csv", key="acc_download")


# ============================================================
# TAB 2: LABELLED DATASET (YOLO ZIP)
# ============================================================

def find_yolo_folders(root: Path) -> list[tuple[Path, Path]]:
    """Every (images folder, labels folder) pair in an extracted YOLO export."""

    pairs = []
    for images_dir in sorted(p for p in root.rglob("images") if p.is_dir()):
        labels_dir = images_dir.parent / "labels"
        if labels_dir.is_dir() and any(f.suffix.lower() in IMAGE_TYPES for f in images_dir.iterdir()):
            pairs.append((images_dir, labels_dir))
    return pairs


def _dataset_check() -> None:

    st.write(
        "Upload frames labelled with boxes around every person, as a **YOLO zip** "
        "(for example exported from Roboflow: *Export - YOLOv8 format*). "
        "This gives precision, recall and F1."
    )

    uploaded = st.file_uploader("Labelled dataset (.zip)", type=["zip"], key="acc_zip")
    person_class = st.number_input("Class number of 'person' in your labels", min_value=0, value=0, step=1,
                                   help="Check data.yaml in the export: the position of 'person' in names, counting from 0.")
    size, threshold, small_people = _model_settings("yolo")

    if uploaded is None or not st.button("Check accuracy", type="primary", key="yolo_run"):
        return

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with zipfile.ZipFile(io.BytesIO(uploaded.getvalue())) as archive:
            archive.extractall(root)

        pairs = find_yolo_folders(root)
        if not pairs:
            st.error("No 'images' and 'labels' folders found in the zip.")
            return

        detector = load_detector(size, threshold, small_people)
        progress = st.progress(0.0, text="Checking images...")

        all_rows, box_parts = [], []
        for images_dir, labels_dir in pairs:
            boxes, _, rows = score_yolo_folder(
                images_dir, labels_dir, detector, int(person_class),
                progress_cb=lambda f: progress.progress(f, text=f"Checking {images_dir.parent.name}..."),
            )
            box_parts.append(boxes)
            all_rows.extend(rows)

    found = sum(b["found_correctly"] for b in box_parts)
    false = sum(b["false_boxes"] for b in box_parts)
    missed = sum(b["missed_people"] for b in box_parts)
    precision = found / (found + false) if found + false else 0.0
    recall = found / (found + missed) if found + missed else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{100 * precision:.1f}%", help="Of the boxes the model drew, how many were real people.")
    c2.metric("Recall", f"{100 * recall:.1f}%", help="Of the real people, how many the model found.")
    c3.metric("F1 score", f"{100 * f1:.1f}%", help="One number combining precision and recall.")
    st.caption(f"Found correctly: {found} - false boxes: {false} - missed people: {missed} (overlap 0.5)")

    metrics = count_metrics([r["true_count"] for r in all_rows], [r["model_count"] for r in all_rows])
    st.subheader("Counting")
    _show_count_result(metrics)

    table = pd.DataFrame(all_rows)
    st.dataframe(table, hide_index=True, **WIDE)
    st.download_button("Download results (CSV)", table.to_csv(index=False), "accuracy_dataset_results.csv",
                       "text/csv", key="yolo_download")


def render_accuracy_page() -> None:

    st.markdown("## Accuracy Check")
    st.caption("Measure how well the people detector works on a store's own cameras.")

    count_tab, dataset_tab = st.tabs(["Quick check (type counts)", "Labelled dataset (precision / recall)"])
    with count_tab:
        _count_check()
    with dataset_tab:
        _dataset_check()
