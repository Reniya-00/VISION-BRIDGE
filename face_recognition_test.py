
import cv2
import numpy as np
import os

# Model paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

YUNET_MODEL = os.path.join(
    BASE_DIR, "models", "face_detection_yunet_2023mar.onnx"
)

SFACE_MODEL = os.path.join(
    BASE_DIR, "models", "face_recognition_sface_2021dec.onnx"
)

# Check models
for path in [YUNET_MODEL, SFACE_MODEL]:
    if not os.path.exists(path):
        raise FileNotFoundError(path)

# Initialize YuNet
detector = cv2.FaceDetectorYN.create(
    YUNET_MODEL,
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

# Initialize SFace
recognizer = cv2.FaceRecognizerSF.create(
    SFACE_MODEL, ""
)

# Create output folder
os.makedirs("test", exist_ok=True)

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam")

reference_feature = None

print("VisionBridge webcam test started")
print("R = Register reference face")
print("T = Capture and test face")
print("Q = Quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable")
        break

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    best_face = None

    if faces is not None and len(faces) > 0:

        # Select largest detected face
        best_face = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        x, y, w, h = best_face[:4].astype(int)

        x = max(0, x)
        y = max(0, y)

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
        "R: Register | T: Test | Q: Quit",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 0),
        2
    )

    cv2.imshow("VisionBridge - Face Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):

        if best_face is not None:

            aligned = recognizer.alignCrop(
                frame, best_face
            )

            reference_feature = recognizer.feature(
                aligned
            )

            cv2.imwrite(
                "test/reference_face.jpg",
                aligned
            )

            print("Reference face registered!")

        else:
            print("No face detected. Try again.")

    elif key == ord("t"):

        if best_face is None:
            print("No face detected.")
            continue

        if reference_feature is None:
            print("Register your face first using R.")
            continue

        aligned = recognizer.alignCrop(
            frame, best_face
        )

        test_feature = recognizer.feature(aligned)

        similarity = recognizer.match(
            reference_feature,
            test_feature,
            cv2.FaceRecognizerSF_FR_COSINE
        )

        cv2.imwrite(
            "test/test_face.jpg",
            aligned
        )

        print("\n--- VISIONBRIDGE RESULT ---")
        print(f"Cosine similarity: {similarity:.4f}")

        if similarity >= 0.363:
            print("RESULT: MATCH")
        else:
            print("RESULT: UNKNOWN")

        print("--------------------------")

    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
