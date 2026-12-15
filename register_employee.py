
import cv2
import sqlite3
import numpy as np
import os

# ---------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

YUNET_MODEL = os.path.join(
    BASE_DIR, "models", "face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL = os.path.join(
    BASE_DIR, "models", "face_recognition_sface_2021dec.onnx"
)

DB_PATH = os.path.join(
    BASE_DIR, "database", "visionbridge.db"
)

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

# ---------------------------------
# 2. INITIALIZE DATABASE
# ---------------------------------

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("PRAGMA foreign_keys = ON")

cursor.execute("""
CREATE TABLE IF NOT EXISTS employees (
    employee_id INTEGER PRIMARY KEY,
    employee_name TEXT NOT NULL,
    department TEXT,
    active INTEGER DEFAULT 1
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS face_embeddings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(employee_id) REFERENCES employees(employee_id)
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id INTEGER NOT NULL,
    date TEXT NOT NULL,
    entry_time TEXT,
    exit_time TEXT,
    status TEXT DEFAULT 'Present',
    FOREIGN KEY(employee_id) REFERENCES employees(employee_id)
)
""")

conn.commit()

# ---------------------------------
# 3. LOAD AI MODELS
# ---------------------------------

if not os.path.exists(YUNET_MODEL):
    raise FileNotFoundError(YUNET_MODEL)

if not os.path.exists(SFACE_MODEL):
    raise FileNotFoundError(SFACE_MODEL)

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

print("\nVISIONBRIDGE EMPLOYEE REGISTRATION")
print("----------------------------------")

# ---------------------------------
# 4. EMPLOYEE DETAILS
# ---------------------------------

employee_id = int(input("Enter Employee ID: "))
employee_name = input("Enter Employee Name: ").strip()
department = input("Enter Department: ").strip()

if not employee_name:
    raise ValueError("Employee name cannot be empty.")

cursor.execute(
    "SELECT employee_id FROM employees WHERE employee_id = ?",
    (employee_id,)
)

if cursor.fetchone():
    print("Employee ID already exists!")
    conn.close()
    raise SystemExit

# ---------------------------------
# 5. OPEN WEBCAM
# ---------------------------------

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    conn.close()
    raise RuntimeError("Cannot open webcam.")

print("\nInstructions:")
print("S = Capture face sample")
print("Q = Finish registration")
print("Capture 5 different face samples.")

features = []

# ---------------------------------
# 6. FACE CAPTURE
# ---------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable.")
        break

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    best_face = None

    if faces is not None and len(faces) > 0:

        best_face = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        x, y, w, h = best_face[:4].astype(int)

        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "Face detected",
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"Samples: {len(features)}/5",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "S: Capture | Q: Finish",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2
    )

    cv2.imshow("VisionBridge Employee Registration", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s"):

        if best_face is None:
            print("No face detected. Try again.")
            continue

        aligned = recognizer.alignCrop(
            frame,
            best_face
        )

        feature = recognizer.feature(aligned)

        features.append(
            np.asarray(feature, dtype=np.float32).copy()
        )

        print(f"Sample {len(features)}/5 captured.")

        if len(features) == 5:
            print("Five samples collected!")
            break

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# ---------------------------------
# 7. SAVE EMPLOYEE AND EMBEDDINGS
# ---------------------------------

if len(features) < 5:
    print("Registration cancelled. Five samples were not collected.")
    conn.close()
    raise SystemExit

try:

    cursor.execute("""
        INSERT INTO employees
        (employee_id, employee_name, department)
        VALUES (?, ?, ?)
    """, (employee_id, employee_name, department))

    for feature in features:

        embedding_blob = feature.tobytes()

        cursor.execute("""
            INSERT INTO face_embeddings
            (employee_id, embedding)
            VALUES (?, ?)
        """, (employee_id, embedding_blob))

    conn.commit()

    print("\n================================")
    print("EMPLOYEE REGISTERED SUCCESSFULLY")
    print("================================")
    print("Employee ID:", employee_id)
    print("Employee Name:", employee_name)
    print("Department:", department)
    print("Face Samples:", len(features))
    print("Database:", DB_PATH)

except Exception:
    conn.rollback()
    raise

finally:
    conn.close()
