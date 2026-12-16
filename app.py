
import os
import sqlite3
import threading
import time
from pathlib import Path
from datetime import date, datetime

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "database" / "visionbridge.db"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

YUNET_MODEL = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
LOGO_PATH = ASSETS_DIR / "aiibotics_logo.png"

THRESHOLD = 0.363
CONFIRMATION_SECONDS = 3.0
TRACK_DISTANCE = 100
TRACK_TIMEOUT = 1.5
UNKNOWN_CONFIRMATION_SECONDS = 1.5
UNKNOWN_CAMERA_NAME = "Office Webcam"

st.set_page_config(
    page_title="VisionBridge | AIibotics",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CORPORATE DESIGN
# ============================================================

st.markdown("""
<style>
.stApp {
    background: #F3F6FB;
    color: #17243B;
}

[data-testid="stSidebar"] {
    background: #10213D;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] hr {
    border-color: #314663;
}

h1, h2, h3 {
    color: #142B50;
}

.hero {
    background: linear-gradient(120deg, #10284D, #1D5599);
    padding: 26px;
    border-radius: 16px;
    color: white;
    margin-bottom: 22px;
}

.hero h2 {
    color: white;
    margin: 0;
}

.hero p {
    color: #D9E8FA;
    margin-top: 8px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E1E8F0;
    border-radius: 13px;
    padding: 17px;
}

div[data-testid="stMetricLabel"] {
    color: #60718A;
}

div[data-testid="stMetricValue"] {
    color: #143D75;
}

.stButton button {
    border-radius: 8px;
}

div.stButton > button[kind="primary"] {
    background: #1753A3;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background: #103D7B;
    color: white;
}

[data-testid="stDataFrame"] {
    border-radius: 10px;
}

.footer {
    text-align: center;
    padding: 20px;
    color: #73829A;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. DATABASE FUNCTIONS
# ============================================================

def get_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    conn = sqlite3.connect(
        str(DB_PATH),
        timeout=15
    )

    conn.execute("PRAGMA foreign_keys = ON")

    return conn


def initialize_unknown_events_table():
    """Create the unknown-events table without changing existing tables/data."""
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS unknown_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_at TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                similarity_score REAL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def record_unknown_event(similarity_score):
    """Record one confirmed unknown-face event; no image is stored."""
    conn = get_connection()
    try:
        detected_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO unknown_events
                (detected_at, camera_name, similarity_score)
            VALUES (?, ?, ?)
            """,
            (detected_at, UNKNOWN_CAMERA_NAME, float(similarity_score))
        )
        conn.commit()
        return detected_at
    finally:
        conn.close()


def get_unknown_events():
    conn = get_connection()
    try:
        return pd.read_sql_query(
            """
            SELECT id, detected_at, camera_name, similarity_score
            FROM unknown_events
            ORDER BY detected_at DESC
            """,
            conn
        )
    finally:
        conn.close()


# This only creates a new table if it does not already exist.
# Existing employee, embedding and attendance records are preserved.
initialize_unknown_events_table()


def get_employees():

    conn = get_connection()

    try:
        return pd.read_sql_query(
            """
            SELECT
                employee_id,
                employee_name,
                department,
                active
            FROM employees
            ORDER BY employee_id
            """,
            conn
        )

    finally:
        conn.close()


def get_attendance():

    conn = get_connection()

    try:
        return pd.read_sql_query(
            """
            SELECT
                a.id,
                a.employee_id,
                e.employee_name,
                e.department,
                a.date,
                a.entry_time,
                a.exit_time,
                a.status
            FROM attendance a
            LEFT JOIN employees e
                ON a.employee_id = e.employee_id
            ORDER BY a.date DESC, a.entry_time DESC
            """,
            conn
        )

    finally:
        conn.close()


def load_employee_embeddings():

    conn = get_connection()

    try:

        rows = conn.execute(
            """
            SELECT
                e.employee_id,
                e.employee_name,
                f.embedding
            FROM employees e
            INNER JOIN face_embeddings f
                ON e.employee_id = f.employee_id
            WHERE e.active = 1
            """
        ).fetchall()

        employees = []

        for employee_id, name, blob in rows:

            embedding = np.frombuffer(
                blob,
                dtype=np.float32
            ).copy()

            if embedding.size > 0:

                employees.append({
                    "employee_id": employee_id,
                    "employee_name": name,
                    "embedding": embedding
                })

        return employees

    finally:
        conn.close()


def mark_attendance(employee_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("BEGIN IMMEDIATE")

        employee = cursor.execute(
            """
            SELECT employee_name
            FROM employees
            WHERE employee_id = ?
            AND active = 1
            """,
            (employee_id,)
        ).fetchone()

        if employee is None:

            conn.rollback()

            return False, "Employee unavailable"

        today = date.today().isoformat()

        current_time = datetime.now().strftime(
            "%H:%M:%S"
        )

        existing = cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE employee_id = ?
            AND date = ?
            """,
            (employee_id, today)
        ).fetchone()

        if existing:

            conn.rollback()

            return False, "Already marked today"

        cursor.execute(
            """
            INSERT INTO attendance
            (
                employee_id,
                date,
                entry_time,
                status
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                employee_id,
                today,
                current_time,
                "Present"
            )
        )

        conn.commit()

        return True, current_time

    except Exception as error:

        conn.rollback()

        return False, str(error)

    finally:
        conn.close()


# ============================================================
# 4. AI MODEL FUNCTIONS
# ============================================================

def create_ai_models():

    if not YUNET_MODEL.exists():
        raise FileNotFoundError(
            f"YuNet model missing: {YUNET_MODEL}"
        )

    if not SFACE_MODEL.exists():
        raise FileNotFoundError(
            f"SFace model missing: {SFACE_MODEL}"
        )

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_MODEL),
        "",
        (320, 320),
        0.7,
        0.3,
        5000
    )

    recognizer = cv2.FaceRecognizerSF.create(
        str(SFACE_MODEL),
        ""
    )

    return detector, recognizer


def cosine_similarity(first, second):

    if first.shape != second.shape:
        return -1.0

    norm_a = np.linalg.norm(first)
    norm_b = np.linalg.norm(second)

    if norm_a == 0 or norm_b == 0:
        return -1.0

    return float(
        np.dot(first, second) / (norm_a * norm_b)
    )


def identify_face(embedding, employee_embeddings):

    best_employee = None
    best_score = -1.0

    for employee in employee_embeddings:

        score = cosine_similarity(
            embedding,
            employee["embedding"]
        )

        if score > best_score:

            best_score = score
            best_employee = employee

    if (
        best_employee is None
        or best_score < THRESHOLD
    ):

        return None, best_score

    return best_employee, best_score


# ============================================================
# 5. VIDEO PROCESSOR
# ============================================================

class VisionBridgeProcessor(VideoProcessorBase):

    def __init__(self):

        self.detector, self.recognizer = create_ai_models()

        self.employee_embeddings = load_employee_embeddings()

        self.tracks = {}

        self.next_track_id = 1

        self.lock = threading.Lock()

        self.last_error = None

    def assign_track(
        self,
        center,
        now,
        unavailable_track_ids
    ):

        best_track_id = None
        best_distance = TRACK_DISTANCE

        for track_id, track in self.tracks.items():

            if track_id in unavailable_track_ids:
                continue

            distance = np.linalg.norm(
                np.array(center) -
                np.array(track["center"])
            )

            if distance < best_distance:

                best_distance = distance
                best_track_id = track_id

        if best_track_id is None:

            best_track_id = self.next_track_id

            self.next_track_id += 1

            self.tracks[best_track_id] = {
                "center": center,
                "employee_id": None,
                "employee_name": None,
                "candidate_since": None,
                "last_seen": now,
                "logged": False,
                "unknown_since": None,
                "unknown_logged": False,
                "score": 0.0
            }

        track = self.tracks[best_track_id]

        track["center"] = center
        track["last_seen"] = now

        return best_track_id, track

    def recv(self, frame):

        image = frame.to_ndarray(
            format="bgr24"
        )

        height, width = image.shape[:2]

        now = time.monotonic()

        try:

            self.detector.setInputSize(
                (width, height)
            )

            _, faces = self.detector.detect(image)

            detections = []

            if faces is not None:

                for face in faces:

                    x, y, w, h = face[:4].astype(int)

                    aligned = self.recognizer.alignCrop(
                        image,
                        face
                    )

                    feature = self.recognizer.feature(
                        aligned
                    )

                    embedding = np.asarray(
                        feature,
                        dtype=np.float32
                    ).flatten()

                    employee, score = identify_face(
                        embedding,
                        self.employee_embeddings
                    )

                    center = (
                        x + w // 2,
                        y + h // 2
                    )

                    detections.append({
                        "box": (x, y, w, h),
                        "center": center,
                        "employee": employee,
                        "score": score
                    })

            # Highest-confidence assignments are processed first.
            detections.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            # Prevent two faces being assigned to the same employee
            # in a single frame.
            used_employee_ids = set()

            for detection in detections:

                employee = detection["employee"]

                if employee is None:
                    continue

                employee_id = employee["employee_id"]

                if employee_id in used_employee_ids:

                    detection["employee"] = None

                else:

                    used_employee_ids.add(employee_id)

            with self.lock:

                used_track_ids = set()

                for detection in detections:

                    x, y, w, h = detection["box"]

                    track_id, track = self.assign_track(
                        detection["center"],
                        now,
                        used_track_ids
                    )

                    used_track_ids.add(track_id)

                    employee = detection["employee"]

                    if employee is None:

                        track["employee_id"] = None
                        track["employee_name"] = None
                        track["candidate_since"] = None
                        track["score"] = detection["score"]

                        if track.get("unknown_since") is None:
                            track["unknown_since"] = now

                        unknown_elapsed = now - track["unknown_since"]

                        if (
                            unknown_elapsed >= UNKNOWN_CONFIRMATION_SECONDS
                            and not track.get("unknown_logged", False)
                        ):
                            try:
                                record_unknown_event(detection["score"])
                                track["unknown_logged"] = True
                                label = "UNKNOWN PERSON | EVENT LOGGED"
                            except Exception as error:
                                self.last_error = f"Unknown-event logging failed: {error}"
                                label = "UNKNOWN PERSON | LOGGING ERROR"
                        elif track.get("unknown_logged", False):
                            label = "UNKNOWN PERSON | LOGGED"
                        else:
                            label = "UNKNOWN PERSON | VERIFYING"

                        color = (40, 40, 230)

                    else:

                        track["unknown_since"] = None
                        track["unknown_logged"] = False

                        employee_id = employee["employee_id"]

                        employee_name = employee["employee_name"]

                        # Start a fresh timer if the identity changes.
                        if track["employee_id"] != employee_id:

                            track["employee_id"] = employee_id

                            track["employee_name"] = employee_name

                            track["candidate_since"] = now

                            track["logged"] = False

                        track["score"] = detection["score"]

                        elapsed = (
                            now - track["candidate_since"]
                            if track["candidate_since"] is not None
                            else 0
                        )

                        # Three-second confirmation.
                        if (
                            elapsed >= CONFIRMATION_SECONDS
                            and not track["logged"]
                        ):

                            success, message = mark_attendance(
                                employee_id
                            )

                            track["logged"] = True

                            if success:

                                label = (
                                    f"{employee_name} | Present"
                                )

                            else:

                                label = (
                                    f"{employee_name} | {message}"
                                )

                        elif track["logged"]:

                            label = (
                                f"{employee_name} | Confirmed"
                            )

                        else:

                            label = (
                                f"{employee_name} | "
                                f"{min(elapsed, CONFIRMATION_SECONDS):.1f}/3 sec"
                            )

                        color = (
                            (30, 190, 90)
                            if track["logged"]
                            else (0, 190, 240)
                        )

                    cv2.rectangle(
                        image,
                        (x, y),
                        (x + w, y + h),
                        color,
                        2
                    )

                    cv2.putText(
                        image,
                        label,
                        (x, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        color,
                        2
                    )

                    cv2.putText(
                        image,
                        f"Track {track_id}",
                        (x, y + h + 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 255),
                        1
                    )

                # Remove expired tracks.
                expired = [
                    track_id
                    for track_id, track in self.tracks.items()
                    if now - track["last_seen"] > TRACK_TIMEOUT
                ]

                for track_id in expired:
                    del self.tracks[track_id]

            cv2.rectangle(
                image,
                (0, 0),
                (width, 42),
                (16, 29, 53),
                -1
            )

            cv2.putText(
                image,
                f"VISIONBRIDGE | Faces: {len(detections)}",
                (14, 27),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            self.last_error = None

        except Exception as error:

            self.last_error = str(error)

            cv2.putText(
                image,
                "Recognition processing error",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# ============================================================
# 6. EMPLOYEE REGISTRATION
# ============================================================

def embedding_from_uploaded_image(image_bytes):

    image_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:

        return None, "Unable to read image."

    height, width = image.shape[:2]

    detector, recognizer = create_ai_models()

    detector.setInputSize(
        (width, height)
    )

    _, faces = detector.detect(image)

    if faces is None or len(faces) != 1:

        return None, (
            "Each image must contain exactly one detected face."
        )

    aligned = recognizer.alignCrop(
        image,
        faces[0]
    )

    feature = recognizer.feature(aligned)

    embedding = np.asarray(
        feature,
        dtype=np.float32
    ).flatten()

    return embedding, None


def save_new_employee(
    employee_id,
    name,
    department,
    embeddings
):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        exists = cursor.execute(
            """
            SELECT 1
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        if exists:

            return False, "Employee ID already exists."

        cursor.execute(
            """
            INSERT INTO employees
            (
                employee_id,
                employee_name,
                department,
                active
            )
            VALUES (?, ?, ?, 1)
            """,
            (
                employee_id,
                name,
                department
            )
        )

        for embedding in embeddings:

            cursor.execute(
                """
                INSERT INTO face_embeddings
                (
                    employee_id,
                    embedding
                )
                VALUES (?, ?)
                """,
                (
                    employee_id,
                    embedding.astype(np.float32).tobytes()
                )
            )

        conn.commit()

        return True, "Employee registered successfully."

    except Exception as error:

        conn.rollback()

        return False, str(error)

    finally:
        conn.close()


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    if LOGO_PATH.exists():

        st.image(
            str(LOGO_PATH),
            use_container_width=True
        )

    else:

        st.markdown("## AIIBOTICS")

    st.markdown(
        """
        <h2 style="text-align:center;color:white;">
            VisionBridge
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.caption(
        "AI Attendance & Store Analytics"
    )

    st.divider()


# Grouped navigation (shown at the top of the sidebar).
# Each entry only sets `page`; the page contents are the sections below.

NAVIGATION = {
    "Employee Attendance": [
        ("Overview", ":material/dashboard:"),
        ("Live Attendance", ":material/videocam:"),
        ("Employees", ":material/badge:"),
        ("Register Employee", ":material/person_add:"),
        ("Attendance Records", ":material/event_available:"),
        ("Unknown Visitors", ":material/person_search:"),
        ("Analytics", ":material/insights:"),
    ],
    "Store Analytics": [
        ("Store Dashboard", ":material/storefront:"),
        ("Cameras & Uploads", ":material/photo_camera:"),
        ("Heatmap Report", ":material/local_fire_department:"),
    ],
    "Settings": [
        ("System Health", ":material/monitor_heart:"),
    ],
}


def _nav_page(title, icon):

    def show():
        pass

    url = title.lower().replace(" & ", "-").replace(" ", "-")
    return st.Page(show, title=title, icon=icon, url_path=url)


selected_page = st.navigation({
    section: [_nav_page(title, icon) for title, icon in items]
    for section, items in NAVIGATION.items()
})
selected_page.run()
page = selected_page.title


with st.sidebar:

    st.caption(
        "Driven by AI, Powered by Robotics"
    )


# ============================================================
# 8. MAIN HEADER
# ============================================================

left, right = st.columns([4, 1])

with left:

    st.title("VisionBridge")

    st.caption(
        "Employee Attendance & Store Analytics | AIibotics"
    )

with right:

    st.markdown(
        f"**{datetime.now().strftime('%d %b %Y')}**"
    )

st.divider()


# ============================================================
# 9. OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <h2>Welcome to VisionBridge</h2>
            <p>
            AI-powered face recognition and employee attendance
            monitoring platform.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:

        employees = get_employees()

        attendance = get_attendance()

        today = date.today().isoformat()

        active = employees[
            employees["active"] == 1
        ]

        today_records = attendance[
            attendance["date"] == today
        ]

        present = today_records[
            "employee_id"
        ].nunique()

        total = len(active)

        absent = max(
            0,
            total - present
        )

        attendance_rate = (
            present / total * 100
            if total > 0 else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Active Employees",
            total
        )

        c2.metric(
            "Present Today",
            present
        )

        c3.metric(
            "Absent Today",
            absent
        )

        c4.metric(
            "Attendance Rate",
            f"{attendance_rate:.1f}%"
        )

        st.subheader(
            "Today's Attendance"
        )

        if today_records.empty:

            st.info(
                "No attendance recorded today."
            )

        else:

            st.dataframe(
                today_records,
                use_container_width=True,
                hide_index=True
            )

        left, right = st.columns(2)

        with left:

            st.subheader(
                "Attendance Distribution"
            )

            chart_data = pd.DataFrame({
                "Status": [
                    "Present",
                    "Absent"
                ],
                "Employees": [
                    present,
                    absent
                ]
            })

            fig = px.pie(
                chart_data,
                names="Status",
                values="Employees",
                hole=0.65,
                color="Status",
                color_discrete_map={
                    "Present": "#13A878",
                    "Absent": "#E6A23C"
                }
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        with right:

            st.subheader(
                "Employee Directory"
            )

            st.dataframe(
                active[
                    [
                        "employee_id",
                        "employee_name",
                        "department"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

    except Exception as error:

        st.error(str(error))


# ============================================================
# 10. LIVE ATTENDANCE
# ============================================================

elif page == "Live Attendance":

    st.markdown(
        """
        <div class="hero">
            <h2>Live Face Recognition</h2>
            <p>
            Continuous video monitoring with multi-face recognition
            and three-second confirmation.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "Start the camera and allow browser camera access. "
        "Keep the employee's face visible for three seconds "
        "for attendance confirmation."
    )

    try:

        employees_with_embeddings = (
            load_employee_embeddings()
        )

        if not employees_with_embeddings:

            st.warning(
                "No active employee face samples found. "
                "Register employees first."
            )

        else:

            st.metric(
                "Active employees with face samples",
                len({
                    item["employee_id"]
                    for item in employees_with_embeddings
                })
            )

            webrtc_streamer(
                key="visionbridge-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=VisionBridgeProcessor,
                media_stream_constraints={
                    "video": True,
                    "audio": False
                },
                rtc_configuration={
                    "iceServers": [
                        {
                            "urls": [
                                "stun:stun.l.google.com:19302"
                            ]
                        }
                    ]
                },
                async_processing=True
            )

    except Exception as error:

        st.error(
            f"Unable to start camera: {error}"
        )

    st.caption(
        "Attendance is saved directly to the existing SQLite database."
    )

    st.warning(
        "This demonstration currently records one entry per employee "
        "per day. Exit detection and repeated entry/exit events are "
        "not implemented."
    )


# ============================================================
# 11. EMPLOYEE MANAGEMENT
# ============================================================

elif page == "Employees":

    st.markdown(
        """
        <div class="hero">
            <h2>Employee Management</h2>
            <p>
            View, edit and manage registered employees.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    employees = get_employees()

    st.dataframe(
        employees,
        use_container_width=True,
        hide_index=True
    )

    if not employees.empty:

        selected_id = st.selectbox(
            "Select Employee",
            employees["employee_id"].tolist()
        )

        selected = employees[
            employees["employee_id"] == selected_id
        ].iloc[0]

        with st.form("edit_employee_form"):

            name = st.text_input(
                "Employee Name",
                value=selected["employee_name"]
            )

            department = st.text_input(
                "Department",
                value=selected["department"] or ""
            )

            active = st.checkbox(
                "Active Employee",
                value=bool(selected["active"])
            )

            submitted = st.form_submit_button(
                "Save Employee Details"
            )

        if submitted:

            if not name.strip():

                st.error(
                    "Employee name cannot be empty."
                )

            else:

                conn = get_connection()

                try:

                    conn.execute(
                        """
                        UPDATE employees
                        SET employee_name = ?,
                            department = ?,
                            active = ?
                        WHERE employee_id = ?
                        """,
                        (
                            name.strip(),
                            department.strip(),
                            int(active),
                            selected_id
                        )
                    )

                    conn.commit()

                    st.success(
                        "Employee details updated successfully."
                    )

                    st.rerun()

                finally:

                    conn.close()


# ============================================================
# 12. REGISTER EMPLOYEE
# ============================================================

elif page == "Register Employee":

    st.markdown(
        """
        <div class="hero">
            <h2>Register New Employee</h2>
            <p>
            Add employee details and five face images.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    employees = get_employees()

    next_id = (
        int(employees["employee_id"].max()) + 1
        if not employees.empty
        else 1
    )

    with st.form("new_employee_form"):

        employee_id = st.number_input(
            "Employee ID",
            min_value=1,
            value=next_id,
            step=1
        )

        name = st.text_input(
            "Employee Name"
        )

        department = st.text_input(
            "Department"
        )

        uploaded_images = st.file_uploader(
            "Upload exactly five face images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True
        )

        submitted = st.form_submit_button(
            "Register Employee",
            type="primary"
        )

    if submitted:

        if not name.strip():

            st.error(
                "Enter employee name."
            )

        elif not department.strip():

            st.error(
                "Enter department."
            )

        elif int(employee_id) in employees[
            "employee_id"
        ].tolist():

            st.error(
                "Employee ID already exists."
            )

        elif uploaded_images is None or len(
            uploaded_images
        ) != 5:

            st.error(
                "Please upload exactly five face images."
            )

        else:

            embeddings = []
            errors = []

            with st.spinner(
                "Processing face images..."
            ):

                for index, uploaded_image in enumerate(
                    uploaded_images,
                    start=1
                ):

                    embedding, error = (
                        embedding_from_uploaded_image(
                            uploaded_image.getvalue()
                        )
                    )

                    if error:

                        errors.append(
                            f"Image {index}: {error}"
                        )

                    else:

                        embeddings.append(embedding)

            if errors:

                for error in errors:
                    st.error(error)

            elif len(embeddings) == 5:

                success, message = save_new_employee(
                    int(employee_id),
                    name.strip(),
                    department.strip(),
                    embeddings
                )

                if success:

                    st.success(message)

                    st.info(
                        "The new employee's face samples are now "
                        "stored in the VisionBridge database."
                    )

                else:

                    st.error(message)


# ============================================================
# 13. ATTENDANCE RECORDS
# ============================================================

elif page == "Attendance Records":

    st.markdown(
        """
        <div class="hero">
            <h2>Attendance Records</h2>
            <p>
            View, filter and export employee attendance.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    attendance = get_attendance()

    if attendance.empty:

        st.info(
            "No attendance records available."
        )

    else:

        names = sorted(
            attendance[
                "employee_name"
            ].dropna().unique().tolist()
        )

        selected_employee = st.selectbox(
            "Filter by Employee",
            ["All Employees"] + names
        )

        filtered = attendance.copy()

        if selected_employee != "All Employees":

            filtered = filtered[
                filtered["employee_name"] == selected_employee
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Attendance CSV",
            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="visionbridge_attendance.csv",
            mime="text/csv"
        )


# ============================================================
# 14. UNKNOWN VISITORS
# ============================================================

elif page == "Unknown Visitors":

    st.markdown(
        """
        <div class="hero">
            <h2>Unknown Visitors</h2>
            <p>
            Review confirmed face detections that did not match an active registered employee.
            Unknown detections are not added to employee attendance.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:
        unknown_events = get_unknown_events()
        today_text = date.today().isoformat()
        today_unknown = unknown_events[
            unknown_events["detected_at"].str.startswith(today_text)
        ] if not unknown_events.empty else unknown_events

        c1, c2 = st.columns(2)
        c1.metric("Unknown detections today", len(today_unknown))
        c2.metric("Total logged events", len(unknown_events))

        st.caption(
            "An event is logged after an unknown face remains detected for "
            f"{UNKNOWN_CONFIRMATION_SECONDS:.1f} seconds. Repeated frames from "
            "the same camera track are not logged repeatedly."
        )

        if unknown_events.empty:
            st.success("No unknown-person events have been recorded.")
        else:
            st.dataframe(
                unknown_events,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Download Unknown Events CSV",
                data=unknown_events.to_csv(index=False).encode("utf-8"),
                file_name="visionbridge_unknown_events.csv",
                mime="text/csv"
            )

        st.info(
            "Privacy note: this version stores event time, camera name and "
            "similarity score only. It does not save face images or identify "
            "the unknown person."
        )

    except Exception as error:
        st.error(f"Unable to load unknown visitor events: {error}")


# ============================================================
# 15. ANALYTICS
# ============================================================

elif page == "Analytics":

    st.markdown(
        """
        <div class="hero">
            <h2>Attendance Analytics</h2>
            <p>
            Understand attendance trends and employee participation.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    attendance = get_attendance()

    if attendance.empty:

        st.info(
            "No attendance data available."
        )

    else:

        attendance["date"] = pd.to_datetime(
            attendance["date"],
            errors="coerce"
        )

        attendance = attendance.dropna(
            subset=["date"]
        )

        daily = (
            attendance.groupby("date")
            .size()
            .reset_index(
                name="Attendance Count"
            )
        )

        fig = px.line(
            daily,
            x="date",
            y="Attendance Count",
            markers=True,
            title="Daily Attendance Trend"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        department_data = (
            attendance.groupby("department")
            .size()
            .reset_index(
                name="Attendance Records"
            )
        )

        fig2 = px.bar(
            department_data,
            x="department",
            y="Attendance Records",
            title="Attendance by Department",
            color_discrete_sequence=["#1D5599"]
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        employee_data = (
            attendance.groupby("employee_name")
            .size()
            .reset_index(
                name="Attendance Days"
            )
        )

        fig3 = px.bar(
            employee_data,
            x="employee_name",
            y="Attendance Days",
            title="Employee Attendance Summary"
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )


# ============================================================
# 15b. STORE ANALYTICS (supermarket crowd heatmaps)
# ============================================================

elif page == "Store Dashboard":

    from store_pages import render_store_dashboard

    render_store_dashboard(get_connection)


elif page == "Cameras & Uploads":

    from store_pages import render_cameras_page

    render_cameras_page(get_connection)


elif page == "Heatmap Report":

    from store_pages import render_heatmap_report

    render_heatmap_report(get_connection)


# ============================================================
# 16. SYSTEM HEALTH
# ============================================================

elif page == "System Health":

    st.markdown(
        """
        <div class="hero">
            <h2>System Health</h2>
            <p>
            Monitor database and AI model availability.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    checks = [
        ("SQLite Database", DB_PATH.exists()),
        ("YuNet Face Detection", YUNET_MODEL.exists()),
        ("SFace Face Recognition", SFACE_MODEL.exists()),
        ("AIibotics Logo", LOGO_PATH.exists())
    ]

    for component, available in checks:

        if available:

            st.success(
                f"{component}: Available"
            )

        else:

            st.error(
                f"{component}: Missing"
            )

    try:

        create_ai_models()

        st.success(
            "YuNet and SFace models loaded successfully."
        )

    except Exception as error:

        st.error(
            f"AI model error: {error}"
        )

    try:

        employees = get_employees()

        attendance = get_attendance()

        c1, c2 = st.columns(2)

        c1.metric(
            "Total Employees",
            len(employees)
        )

        c2.metric(
            "Attendance Records",
            len(attendance)
        )

    except Exception as error:

        st.error(
            f"Database error: {error}"
        )


# ============================================================
# 17. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <h3 style="color:#1753A3;">VISIONBRIDGE</h3>
        <p>
        Driven by AI, Powered by Robotics
        </p>
        <p>
        AIibotics | Intelligent Attendance Management
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
