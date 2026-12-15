
import cv2
import sqlite3
import numpy as np
import os
import time
from datetime import datetime

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

YUNET_MODEL = os.path.join(
    BASE_DIR, "models",
    "face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL = os.path.join(
    BASE_DIR, "models",
    "face_recognition_sface_2021dec.onnx"
)

DB_PATH = os.path.join(
    BASE_DIR, "database",
    "visionbridge.db"
)

CAMERA_INDEX = 0

# Initial SFace similarity threshold.
# Calibrate this using genuine and unknown-person tests.
THRESHOLD = 0.363

CONFIRMATION_TIME = 2.0

# =====================================================
# 2. CHECK REQUIRED FILES
# =====================================================

print("\n========================================")
print("       VISIONBRIDGE ATTENDANCE SYSTEM")
print("========================================")

for path in [YUNET_MODEL, SFACE_MODEL, DB_PATH]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

print("[OK] Models and database found")


# =====================================================
# 3. DATABASE CONNECTION
# =====================================================

def get_connection():
    return sqlite3.connect(DB_PATH)


# Verify existing attendance table

conn = get_connection()

columns = [
    row[1]
    for row in conn.execute(
        "PRAGMA table_info(attendance)"
    ).fetchall()
]

required_columns = [
    "id",
    "employee_id",
    "date",
    "entry_time",
    "exit_time",
    "status"
]

if not all(col in columns for col in required_columns):
    conn.close()
    raise RuntimeError(
        f"Attendance table has unexpected columns: {columns}"
    )

conn.close()

print("[OK] Existing attendance table verified")


# =====================================================
# 4. LOAD REGISTERED EMPLOYEES
# =====================================================

def load_employees():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            e.employee_id,
            e.employee_name,
            f.embedding
        FROM employees e
        INNER JOIN face_embeddings f
        ON e.employee_id = f.employee_id
    """)

    rows = cursor.fetchall()
    conn.close()

    employees = {}

    for employee_id, employee_name, blob in rows:

        embedding = np.frombuffer(
            blob,
            dtype=np.float32
        ).reshape(1, -1).copy()

        employees.setdefault(
            employee_id,
            {
                "name": employee_name,
                "embeddings": []
            }
        )["embeddings"].append(embedding)

    if not employees:
        raise RuntimeError(
            "No registered employees found in database."
        )

    print("\nREGISTERED EMPLOYEES")
    print("----------------------------------------")

    for emp_id, data in employees.items():

        print(
            f"ID: {emp_id} | "
            f"Name: {data['name']} | "
            f"Samples: {len(data['embeddings'])}"
        )

    print("----------------------------------------")

    return employees


employee_database = load_employees()


# =====================================================
# 5. AUTOMATIC ATTENDANCE FUNCTION
# =====================================================

def mark_attendance(employee_id):

    conn = get_connection()
    cursor = conn.cursor()

    now = datetime.now()

    today = now.strftime("%Y-%m-%d")
    entry_time = now.strftime("%H:%M:%S")

    # Check if employee already has attendance today

    cursor.execute("""
        SELECT id
        FROM attendance
        WHERE employee_id = ?
        AND date = ?
    """, (
        employee_id,
        today
    ))

    existing = cursor.fetchone()

    if existing:

        conn.close()

        print(
            f"[ALREADY MARKED] "
            f"Employee ID: {employee_id}"
        )

        return False

    # Insert attendance into existing table

    cursor.execute("""
        INSERT INTO attendance
        (
            employee_id,
            date,
            entry_time,
            status
        )
        VALUES (?, ?, ?, ?)
    """, (
        employee_id,
        today,
        entry_time,
        "Present"
    ))

    conn.commit()
    conn.close()

    print("\n========================================")
    print("[ATTENDANCE SUCCESSFULLY RECORDED]")
    print(f"Employee ID : {employee_id}")
    print(f"Date        : {today}")
    print(f"Entry Time  : {entry_time}")
    print("Status      : Present")
    print("========================================")

    return True


# =====================================================
# 6. LOAD YUNET AND SFACE MODELS
# =====================================================

detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL,
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL,
    ""
)

print("\n[OK] YuNet face detection loaded")
print("[OK] SFace face recognition loaded")


# =====================================================
# 7. OPEN WEBCAM
# =====================================================

cap = cv2.VideoCapture(
    CAMERA_INDEX,
    cv2.CAP_DSHOW
)

if not cap.isOpened():

    raise RuntimeError(
        "Unable to open webcam. Check camera permissions."
    )

print("[OK] Webcam connected")


# =====================================================
# 8. TRACK EMPLOYEE RECOGNITION
# =====================================================

candidate_since = {}
last_seen = {}

logged_this_session = set()

print("\nINSTRUCTIONS")
print("----------------------------------------")
print("1. Stand in front of the camera.")
print("2. Hold your face steady for 2 seconds.")
print("3. Attendance will be recorded automatically.")
print("4. Unknown people will not be recorded.")
print("5. Already marked employees will not be duplicated.")
print("6. Press Q to quit.")
print("----------------------------------------")


# =====================================================
# 9. MAIN CAMERA LOOP
# =====================================================

try:

    while True:

        ret, frame = cap.read()

        if not ret:
            print("[ERROR] Camera frame unavailable")
            break

        height, width = frame.shape[:2]

        detector.setInputSize((width, height))

        _, faces = detector.detect(frame)

        current_time = time.monotonic()

        seen_employees = set()

        # ---------------------------------------------
        # FACE DETECTION
        # ---------------------------------------------

        if faces is not None:

            for face in faces:

                x, y, w, h = face[:4].astype(int)

                # Align detected face

                aligned_face = recognizer.alignCrop(
                    frame,
                    face
                )

                # Extract live face embedding

                live_feature = recognizer.feature(
                    aligned_face
                )

                best_score = -1.0
                best_employee_id = None
                best_employee = None

                # -------------------------------------
                # COMPARE WITH REGISTERED EMPLOYEES
                # -------------------------------------

                for emp_id, data in employee_database.items():

                    employee_score = max(
                        recognizer.match(
                            live_feature,
                            saved_feature,
                            cv2.FaceRecognizerSF_FR_COSINE
                        )
                        for saved_feature in data["embeddings"]
                    )

                    if employee_score > best_score:

                        best_score = employee_score
                        best_employee_id = emp_id
                        best_employee = data

                # -------------------------------------
                # RECOGNITION DECISION
                # -------------------------------------

                if best_score >= THRESHOLD:

                    seen_employees.add(best_employee_id)

                    employee_name = best_employee["name"]

                    color = (0, 255, 0)

                    # Start confirmation timer

                    if best_employee_id not in candidate_since:

                        candidate_since[best_employee_id] = (
                            current_time
                        )

                    last_seen[best_employee_id] = current_time

                    elapsed = (
                        current_time -
                        candidate_since[best_employee_id]
                    )

                    if elapsed >= CONFIRMATION_TIME:

                        if best_employee_id not in logged_this_session:

                            mark_attendance(best_employee_id)

                            # Avoid repeated database attempts
                            # during this camera session.

                            logged_this_session.add(
                                best_employee_id
                            )

                        label = f"{employee_name} - PRESENT"

                    else:

                        label = f"{employee_name} - VERIFYING"

                else:

                    label = "UNKNOWN"
                    color = (0, 0, 255)

                # -------------------------------------
                # DRAW FACE BOUNDING BOX
                # -------------------------------------

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"Score: {best_score:.3f}",
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1
                )

        # ---------------------------------------------
        # RESET TEMPORARY CANDIDATES
        # ---------------------------------------------

        for emp_id in list(candidate_since.keys()):

            if emp_id not in seen_employees:

                if (
                    current_time -
                    last_seen.get(emp_id, current_time)
                ) > 1.5:

                    candidate_since.pop(emp_id, None)
                    last_seen.pop(emp_id, None)

        # ---------------------------------------------
        # DISPLAY SYSTEM INFORMATION
        # ---------------------------------------------

        cv2.putText(
            frame,
            "VISIONBRIDGE ATTENDANCE SYSTEM",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Marked this session: {len(logged_this_session)}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "VisionBridge - Automatic Attendance",
            frame
        )

        # Press Q to exit

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


except KeyboardInterrupt:

    print("\n[INFO] Attendance system stopped by user")


finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\n========================================")
    print("VISIONBRIDGE SESSION COMPLETED")
    print(f"Employees marked this session: {len(logged_this_session)}")
    print("Attendance saved in SQLite database")
    print("========================================")
