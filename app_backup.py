
import os
import sqlite3
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "database" / "visionbridge.db"
LOGO_PATH = BASE_DIR / "assets" / "aiibotics_logo.png"

YUNET_MODEL = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = BASE_DIR / "models" / "face_recognition_sface_2021dec.onnx"

# Keep this provisional threshold consistent with your
# existing recognition script. Calibrate before deployment.
RECOGNITION_THRESHOLD = 0.363

REQUIRED_SAMPLES = 5

st.set_page_config(
    page_title="VisionBridge | AIibotics",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================================
# 2. PROFESSIONAL DASHBOARD STYLING
# ==========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F5F7FC;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #082D78 0%, #061D50 100%);
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    .brand-title {
        font-size: 31px;
        font-weight: 800;
        color: #103C9B;
        margin-bottom: 0px;
    }

    .brand-subtitle {
        font-size: 14px;
        color: #64748B;
        margin-top: 0px;
    }

    .hero {
        background: linear-gradient(110deg, #082D78, #1557C0);
        padding: 27px;
        border-radius: 16px;
        color: white;
        margin-bottom: 22px;
    }

    .hero h2 {
        color: white;
        margin-bottom: 5px;
    }

    .hero p {
        color: #E3EDFF;
        margin-bottom: 0px;
    }

    .metric-card {
        background: white;
        border: 1px solid #E5EAF3;
        border-radius: 14px;
        padding: 19px;
        box-shadow: 0 3px 12px rgba(15, 40, 90, 0.04);
    }

    .metric-label {
        color: #64748B;
        font-size: 13px;
        font-weight: 600;
    }

    .metric-value {
        color: #103C9B;
        font-size: 30px;
        font-weight: 800;
        margin-top: 6px;
    }

    .metric-note {
        color: #64748B;
        font-size: 12px;
    }

    .section-heading {
        color: #123B88;
        font-size: 21px;
        font-weight: 750;
        margin-top: 12px;
    }

    .success-panel {
        background: #EAF8EF;
        border: 1px solid #B8E5C7;
        padding: 18px;
        border-radius: 12px;
        color: #166534;
    }

    .info-panel {
        background: #EEF4FF;
        border: 1px solid #D4E3FF;
        padding: 16px;
        border-radius: 12px;
        color: #17418F;
    }

    div.stButton > button[kind="primary"] {
        background-color: #1249B5;
        border: none;
        border-radius: 9px;
        font-weight: 650;
    }

    div.stButton > button[kind="primary"]:hover {
        background-color: #082D78;
        color: white;
    }

    h1, h2, h3 {
        color: #123B88;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #E5EAF3;
        padding: 14px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. DATABASE FUNCTIONS
# ==========================================================

def get_connection():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def get_employees():
    conn = get_connection()
    try:
        return pd.read_sql_query(
            """
            SELECT employee_id, employee_name, department, active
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


def get_employee_embeddings():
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


# ==========================================================
# 4. AI MODEL LOADING
# ==========================================================

@st.cache_resource
def load_ai_models():

    if not YUNET_MODEL.exists():
        raise FileNotFoundError(f"YuNet model missing: {YUNET_MODEL}")

    if not SFACE_MODEL.exists():
        raise FileNotFoundError(f"SFace model missing: {SFACE_MODEL}")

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


def extract_embedding(image_bytes):

    image_array = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if frame is None:
        return None, None, "Unable to read image."

    height, width = frame.shape[:2]

    detector, recognizer = load_ai_models()

    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)

    if faces is None or len(faces) == 0:
        return None, None, "No face detected. Please try again."

    if len(faces) > 1:
        return None, None, "Multiple faces detected. Only one person should be in the image."

    face = faces[0]

    aligned_face = recognizer.alignCrop(frame, face)
    feature = recognizer.feature(aligned_face)

    embedding = np.asarray(
        feature,
        dtype=np.float32
    ).flatten()

    x, y, w, h = face[:4].astype(int)

    preview = frame.copy()

    cv2.rectangle(
        preview,
        (x, y),
        (x + w, y + h),
        (0, 220, 80),
        3
    )

    cv2.putText(
        preview,
        "Face detected",
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 80),
        2
    )

    preview = cv2.cvtColor(
        preview,
        cv2.COLOR_BGR2RGB
    )

    return embedding, preview, "Face detected successfully."


# ==========================================================
# 5. FACE MATCHING
# ==========================================================

def cosine_similarity(first, second):

    if first.shape != second.shape:
        return -1.0

    first_norm = np.linalg.norm(first)
    second_norm = np.linalg.norm(second)

    if first_norm == 0 or second_norm == 0:
        return -1.0

    return float(
        np.dot(first, second) /
        (first_norm * second_norm)
    )


def recognize_employee(new_embedding):

    stored_employees = get_employee_embeddings()

    if not stored_employees:
        return None, None

    best_employee = None
    best_score = -1.0

    for item in stored_employees:

        score = cosine_similarity(
            new_embedding,
            item["embedding"]
        )

        if score > best_score:
            best_score = score
            best_employee = item

    if best_employee is None:
        return None, None

    if best_score < RECOGNITION_THRESHOLD:
        return None, best_score

    return best_employee, best_score


# ==========================================================
# 6. ATTENDANCE RECORDING
# ==========================================================

def mark_attendance(employee_id):

    conn = get_connection()

    try:

        cursor = conn.cursor()
        cursor.execute("BEGIN IMMEDIATE")

        # Confirm that employee is still active.
        employee = cursor.execute(
            """
            SELECT employee_name
            FROM employees
            WHERE employee_id = ? AND active = 1
            """,
            (employee_id,)
        ).fetchone()

        if employee is None:
            conn.rollback()
            return False, "Employee is inactive or does not exist."

        today = date.today().isoformat()
        current_time = datetime.now().strftime("%H:%M:%S")

        existing = cursor.execute(
            """
            SELECT id
            FROM attendance
            WHERE employee_id = ? AND date = ?
            """,
            (employee_id, today)
        ).fetchone()

        if existing:
            conn.rollback()
            return False, (
                f"Attendance already exists for {employee[0]} today."
            )

        cursor.execute(
            """
            INSERT INTO attendance
            (employee_id, date, entry_time, status)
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


# ==========================================================
# 7. SAVE NEW EMPLOYEE
# ==========================================================

def save_employee(employee_id, name, department, embeddings):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        existing = cursor.execute(
            """
            SELECT employee_id
            FROM employees
            WHERE employee_id = ?
            """,
            (employee_id,)
        ).fetchone()

        if existing:
            return False, "Employee ID already exists."

        cursor.execute(
            """
            INSERT INTO employees
            (employee_id, employee_name, department, active)
            VALUES (?, ?, ?, 1)
            """,
            (employee_id, name, department)
        )

        for embedding in embeddings:

            cursor.execute(
                """
                INSERT INTO face_embeddings
                (employee_id, embedding)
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


# ==========================================================
# 8. SIDEBAR
# ==========================================================

with st.sidebar:

    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.markdown(
            "<h2 style='color:white'>AIIBOTICS</h2>",
            unsafe_allow_html=True
        )

    st.markdown(
        """
        <div style="text-align:center; margin-bottom:22px;">
            <h2 style="color:white; margin-bottom:0;">
                VisionBridge
            </h2>
            <p style="color:#D8E5FF; font-size:12px;">
                AI-Powered Attendance System
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "MAIN MENU",
        [
            "Dashboard",
            "Capture Attendance",
            "Employee Management",
            "Register Employee",
            "Attendance History",
            "Reports & Analytics",
            "System Status"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("Driven by AI, Powered by Robotics")

    st.caption("VisionBridge Demo | AIibotics")


# ==========================================================
# 9. HEADER
# ==========================================================

col_logo, col_header = st.columns([1, 5])

with col_logo:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=150)

with col_header:
    st.markdown(
        '<div class="brand-title">VisionBridge</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="brand-subtitle">'
        'Intelligent Employee Attendance Management'
        '</div>',
        unsafe_allow_html=True
    )

st.divider()


# ==========================================================
# 10. DASHBOARD OVERVIEW
# ==========================================================

if page == "Dashboard":

    st.markdown(
        """
        <div class="hero">
            <h2>Welcome to VisionBridge</h2>
            <p>
                AI-powered employee identification and attendance
                monitoring by AIibotics.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    try:

        employees = get_employees()
        attendance = get_attendance()

        today = date.today().isoformat()

        active_employees = employees[
            employees["active"] == 1
        ]

        today_records = attendance[
            attendance["date"] == today
        ]

        present_ids = today_records[
            "employee_id"
        ].dropna().unique()

        total_employees = len(active_employees)
        present_count = len(present_ids)
        absent_count = max(
            0,
            total_employees - present_count
        )

        attendance_rate = (
            (present_count / total_employees) * 100
            if total_employees else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Active Employees",
            total_employees
        )

        c2.metric(
            "Present Today",
            present_count
        )

        c3.metric(
            "Absent Today",
            absent_count
        )

        c4.metric(
            "Attendance Rate",
            f"{attendance_rate:.1f}%"
        )

        st.markdown(
            '<div class="section-heading">Today\'s Attendance</div>',
            unsafe_allow_html=True
        )

        if today_records.empty:
            st.info("No attendance has been captured today.")
        else:
            st.dataframe(
                today_records[
                    [
                        "employee_id",
                        "employee_name",
                        "department",
                        "entry_time",
                        "status"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        left, right = st.columns(2)

        with left:

            st.markdown("### Attendance Distribution")

            if total_employees > 0:

                chart_data = pd.DataFrame({
                    "Status": ["Present", "Absent"],
                    "Employees": [
                        present_count,
                        absent_count
                    ]
                })

                fig = px.pie(
                    chart_data,
                    names="Status",
                    values="Employees",
                    hole=0.65,
                    color="Status",
                    color_discrete_map={
                        "Present": "#16A36A",
                        "Absent": "#E5A000"
                    }
                )

                fig.update_layout(
                    margin=dict(t=15, b=15, l=15, r=15),
                    legend_title_text=""
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            else:
                st.info("No active employees.")

        with right:

            st.markdown("### Employee Overview")

            if employees.empty:
                st.info("No employees registered.")
            else:
                st.dataframe(
                    employees[
                        [
                            "employee_id",
                            "employee_name",
                            "department",
                            "active"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

        st.caption(
            f"Dashboard last refreshed: {datetime.now().strftime('%d %b %Y, %H:%M:%S')}"
        )

    except Exception as error:
        st.error(f"Dashboard error: {error}")


# ==========================================================
# 11. CAPTURE ATTENDANCE
# ==========================================================

elif page == "Capture Attendance":

    st.markdown(
        """
        <div class="hero">
            <h2>Capture Attendance</h2>
            <p>
                Identify an employee using AI face recognition
                and record their attendance.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "Position one employee's face clearly in the camera. "
        "Capture the photo and select Verify & Mark Attendance."
    )

    camera_col, result_col = st.columns([1.15, 0.85])

    with camera_col:

        st.markdown("### Camera Capture")

        captured_photo = st.camera_input(
            "Take an employee photo",
            key="attendance_camera"
        )

    with result_col:

        st.markdown("### Recognition Result")

        if captured_photo is None:

            st.markdown(
                """
                <div class="info-panel">
                    <h4>Waiting for capture</h4>
                    <p>
                        The employee's identity and attendance
                        result will appear here after capture.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    if captured_photo is not None:

        if st.button(
            "Verify & Mark Attendance",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Detecting face and identifying employee..."
            ):

                try:

                    embedding, preview, message = extract_embedding(
                        captured_photo.getvalue()
                    )

                    if embedding is None:

                        st.error(message)

                    else:

                        st.image(
                            preview,
                            caption="Face detection result",
                            use_container_width=True
                        )

                        employee, score = recognize_employee(
                            embedding
                        )

                        if employee is None:

                            st.error(
                                "Unknown employee. "
                                "No attendance was recorded."
                            )

                            if score is not None:
                                st.write(
                                    f"Best similarity score: {score:.3f}"
                                )

                        else:

                            st.success(
                                f"Employee recognized: "
                                f"{employee['employee_name']}"
                            )

                            st.write(
                                f"Employee ID: "
                                f"{employee['employee_id']}"
                            )

                            st.write(
                                f"Similarity score: {score:.3f}"
                            )

                            success, result = mark_attendance(
                                employee["employee_id"]
                            )

                            if success:

                                st.markdown(
                                    f"""
                                    <div class="success-panel">
                                        <h3>✓ Attendance Recorded</h3>
                                        <b>Employee:</b>
                                        {employee['employee_name']}<br>
                                        <b>Employee ID:</b>
                                        {employee['employee_id']}<br>
                                        <b>Date:</b>
                                        {date.today().isoformat()}<br>
                                        <b>Entry Time:</b>
                                        {result}<br>
                                        <b>Status:</b> Present
                                    </div>
                                    """,
                                    unsafe_allow_html=True
                                )

                            else:

                                st.warning(result)

                except Exception as error:

                    st.error(
                        f"Recognition failed: {error}"
                    )


# ==========================================================
# 12. EMPLOYEE MANAGEMENT
# ==========================================================

elif page == "Employee Management":

    st.markdown(
        """
        <div class="hero">
            <h2>Employee Management</h2>
            <p>Manage employee information and active status.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    employees = get_employees()

    st.markdown("### Registered Employees")

    st.dataframe(
        employees,
        use_container_width=True,
        hide_index=True
    )

    if not employees.empty:

        selected_id = st.selectbox(
            "Select Employee to Edit",
            employees["employee_id"].tolist(),
            format_func=lambda employee_id: (
                f"{employee_id} - "
                f"{employees.loc[employees['employee_id'] == employee_id, 'employee_name'].iloc[0]}"
            )
        )

        selected = employees[
            employees["employee_id"] == selected_id
        ].iloc[0]

        with st.form("edit_employee"):

            new_name = st.text_input(
                "Employee Name",
                value=selected["employee_name"]
            )

            new_department = st.text_input(
                "Department",
                value=selected["department"] or ""
            )

            new_active = st.checkbox(
                "Employee Active",
                value=bool(selected["active"])
            )

            update = st.form_submit_button(
                "Save Employee Changes"
            )

        if update:

            if not new_name.strip():
                st.error("Employee name cannot be empty.")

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
                            new_name.strip(),
                            new_department.strip(),
                            int(new_active),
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


# ==========================================================
# 13. REGISTER EMPLOYEE
# ==========================================================

elif page == "Register Employee":

    st.markdown(
        """
        <div class="hero">
            <h2>Register New Employee</h2>
            <p>
                Add an employee and capture five face samples
                using YuNet and SFace.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    employees = get_employees()

    next_id = (
        int(employees["employee_id"].max()) + 1
        if not employees.empty else 1
    )

    with st.form("new_employee_details"):

        employee_id = st.number_input(
            "Employee ID",
            min_value=1,
            value=next_id,
            step=1
        )

        employee_name = st.text_input("Employee Name")
        department = st.text_input("Department")

        details_submitted = st.form_submit_button(
            "Confirm Employee Details"
        )

    if details_submitted:

        if not employee_name.strip():
            st.error("Enter employee name.")

        elif not department.strip():
            st.error("Enter department.")

        elif employee_id in employees["employee_id"].tolist():
            st.error("Employee ID already exists.")

        else:

            st.session_state.reg_id = int(employee_id)
            st.session_state.reg_name = employee_name.strip()
            st.session_state.reg_department = department.strip()
            st.session_state.reg_samples = []
            st.session_state.reg_camera_number = 0

            st.success(
                "Employee details confirmed. Start capturing samples."
            )

    if "reg_id" in st.session_state:

        samples = st.session_state.reg_samples

        st.divider()

        st.subheader(
            f"Face Capture: {st.session_state.reg_name}"
        )

        st.progress(
            len(samples) / REQUIRED_SAMPLES
        )

        st.write(
            f"Face samples captured: "
            f"{len(samples)} / {REQUIRED_SAMPLES}"
        )

        if len(samples) < REQUIRED_SAMPLES:

            camera_number = st.session_state.reg_camera_number

            photo = st.camera_input(
                f"Capture sample {len(samples) + 1}",
                key=f"registration_camera_{camera_number}"
            )

            if photo is not None:

                if st.button(
                    "Process Face Sample",
                    type="primary"
                ):

                    with st.spinner(
                        "Processing face using YuNet and SFace..."
                    ):

                        embedding, preview, message = extract_embedding(
                            photo.getvalue()
                        )

                    if embedding is None:

                        st.error(message)

                    else:

                        st.session_state.reg_samples.append(
                            embedding
                        )

                        st.session_state.reg_camera_number += 1

                        st.success(
                            f"Sample {len(st.session_state.reg_samples)} captured."
                        )

                        st.rerun()

        if len(samples) == REQUIRED_SAMPLES:

            st.success(
                "All five face samples are ready."
            )

            if st.button(
                "Save New Employee",
                type="primary",
                use_container_width=True
            ):

                success, message = save_employee(
                    st.session_state.reg_id,
                    st.session_state.reg_name,
                    st.session_state.reg_department,
                    samples
                )

                if success:

                    st.success(message)

                    for key in [
                        "reg_id",
                        "reg_name",
                        "reg_department",
                        "reg_samples",
                        "reg_camera_number"
                    ]:
                        st.session_state.pop(key, None)

                    st.rerun()

                else:

                    st.error(message)

        if st.button("Cancel Registration"):

            for key in [
                "reg_id",
                "reg_name",
                "reg_department",
                "reg_samples",
                "reg_camera_number"
            ]:
                st.session_state.pop(key, None)

            st.rerun()


# ==========================================================
# 14. ATTENDANCE HISTORY
# ==========================================================

elif page == "Attendance History":

    st.markdown(
        """
        <div class="hero">
            <h2>Attendance History</h2>
            <p>Search and review recorded employee attendance.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    attendance = get_attendance()

    if attendance.empty:

        st.info("No attendance records available.")

    else:

        employees = get_employees()

        employee_options = ["All Employees"] + [
            f"{row.employee_id} - {row.employee_name}"
            for row in employees.itertuples()
        ]

        selected_employee = st.selectbox(
            "Filter Employee",
            employee_options
        )

        selected_date = st.date_input(
            "Filter Date (optional)",
            value=None
        )

        filtered = attendance.copy()

        if selected_employee != "All Employees":

            selected_id = int(
                selected_employee.split(" - ")[0]
            )

            filtered = filtered[
                filtered["employee_id"] == selected_id
            ]

        if selected_date is not None:

            filtered = filtered[
                filtered["date"] == selected_date.isoformat()
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        csv_data = filtered.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Attendance CSV",
            data=csv_data,
            file_name="visionbridge_attendance.csv",
            mime="text/csv"
        )


# ==========================================================
# 15. REPORTS AND ANALYTICS
# ==========================================================

elif page == "Reports & Analytics":

    st.markdown(
        """
        <div class="hero">
            <h2>Reports & Analytics</h2>
            <p>Understand employee attendance trends.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    attendance = get_attendance()

    if attendance.empty:

        st.info("Attendance data is not available yet.")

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
            .reset_index(name="Attendance Count")
        )

        st.subheader("Daily Attendance Trend")

        fig = px.line(
            daily,
            x="date",
            y="Attendance Count",
            markers=True,
            title="Number of attendance records per day"
        )

        fig.update_traces(
            line=dict(width=3, color="#174DB5")
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Department Attendance")

        department_data = (
            attendance.groupby("department")
            .size()
            .reset_index(name="Attendance Records")
        )

        fig2 = px.bar(
            department_data,
            x="department",
            y="Attendance Records",
            color="department",
            title="Attendance records by department"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.subheader("Monthly Attendance")

        attendance["month"] = attendance["date"].dt.strftime(
            "%Y-%m"
        )

        monthly = (
            attendance.groupby("month")
            .size()
            .reset_index(name="Attendance Records")
        )

        st.dataframe(
            monthly,
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# 16. SYSTEM STATUS
# ==========================================================

elif page == "System Status":

    st.markdown(
        """
        <div class="hero">
            <h2>System Status</h2>
            <p>VisionBridge component and connection checks.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    components = [
        ("SQLite Database", DB_PATH.exists()),
        ("YuNet Face Detection Model", YUNET_MODEL.exists()),
        ("SFace Recognition Model", SFACE_MODEL.exists()),
        ("AIibotics Company Logo", LOGO_PATH.exists()),
    ]

    for name, available in components:

        if available:
            st.success(f"✓ {name} — Available")
        else:
            st.error(f"✗ {name} — Not found")

    st.divider()

    st.markdown("### Software Information")

    st.write("Python application: Streamlit")
    st.write(f"OpenCV version: {cv2.__version__}")
    st.write(f"Database path: {DB_PATH}")
    st.write(f"Model directory: {BASE_DIR / 'models'}")

    try:

        detector, recognizer = load_ai_models()

        st.success("YuNet and SFace models loaded successfully.")

    except Exception as error:

        st.error(f"AI model loading error: {error}")

    try:

        employees = get_employees()
        attendance = get_attendance()

        st.metric(
            "Registered Employees",
            len(employees)
        )

        st.metric(
            "Attendance Records",
            len(attendance)
        )

    except Exception as error:

        st.error(f"Database check failed: {error}")


# ==========================================================
# 17. FOOTER
# ==========================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <p style="color:#17418F; font-weight:700; margin-bottom:3px;">
            VISIONBRIDGE
        </p>
        <p style="color:#64748B; font-size:12px;">
            Driven by AI, Powered by Robotics | AIibotics
        </p>
        <p style="color:#94A3B8; font-size:11px;">
            AI-Powered Employee Attendance Management System
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
