"""
Vision Bridge - accuracy check for the people detector.

Two ways to test:

1. COUNT ACCURACY (easy, no labelling tool needed)
   Take sample frames from a store video, type how many people are really
   in each one, and compare with the model's count.

       python accuracy_check.py extract store.mp4 --frames 30 --out accuracy_test
       (open accuracy_test/counts.csv in Excel, fill the true_count column, save)
       python accuracy_check.py score accuracy_test --model small --conf 0.3

2. BOX ACCURACY (precision / recall / F1)
   Needs frames labelled with boxes, e.g. exported from Roboflow in YOLO format
   (an images folder and a labels folder with one .txt per image).

       python accuracy_check.py score-yolo dataset/images dataset/labels --person-class 0

   precision = of the boxes the model drew, how many were real people
   recall    = of the real people, how many the model found
   F1        = one number combining both
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional

import cv2
import numpy as np

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# 1. SAMPLE FRAMES FROM A VIDEO
# ============================================================

def sample_frames(video_path: str | Path, count: int) -> list[tuple[int, float, np.ndarray]]:
    """`count` frames spread evenly over the video: (frame number, seconds, BGR frame)."""

    capture = cv2.VideoCapture(str(video_path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25

    if total <= 0:
        capture.release()
        raise ValueError("Could not read the video. Is it a valid mp4/avi/mov file?")

    count = max(1, min(int(count), total))
    wanted = np.linspace(0, total - 1, count + 2)[1:-1].astype(int) if count < total else np.arange(total)

    frames = []
    for index in wanted:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            frames.append((int(index), float(index / fps), frame))

    capture.release()
    return frames


def export_frames(video_path: str | Path, out_dir: str | Path, count: int = 30) -> Path:
    """Save sample frames as JPGs plus a counts.csv with an empty true_count column to fill in."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, seconds, frame in sample_frames(video_path, count):
        name = f"frame_{index:06d}.jpg"
        cv2.imwrite(str(out_dir / name), frame)
        rows.append({"image": name, "time_s": round(seconds, 1), "true_count": ""})

    csv_path = out_dir / "counts.csv"
    with open(csv_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "time_s", "true_count"])
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


# ============================================================
# 2. COUNT ACCURACY
# ============================================================

def count_metrics(true_counts: Iterable[int], predicted_counts: Iterable[int]) -> dict:
    """
    Compare true and predicted people counts per frame.

    count_accuracy_pct : 100 - (total counting mistakes / total real people) * 100
    exact_pct          : frames where the count was exactly right
    within_one_pct     : frames off by at most one person
    mean_error         : average people missed or extra per frame
    bias               : negative = model misses people, positive = counts extra
    """

    true = np.asarray(list(true_counts), dtype=float)
    pred = np.asarray(list(predicted_counts), dtype=float)

    if len(true) != len(pred):
        raise ValueError("true and predicted lists must be the same length")
    if len(true) == 0:
        raise ValueError("no frames to score")

    errors = np.abs(pred - true)
    true_total = float(true.sum())

    if true_total > 0:
        accuracy = max(0.0, 100.0 * (1 - errors.sum() / true_total))
    else:
        accuracy = 100.0 if errors.sum() == 0 else 0.0

    return {
        "frames": int(len(true)),
        "true_people": int(true_total),
        "model_people": int(pred.sum()),
        "count_accuracy_pct": round(accuracy, 1),
        "exact_pct": round(100.0 * float(np.mean(errors == 0)), 1),
        "within_one_pct": round(100.0 * float(np.mean(errors <= 1)), 1),
        "mean_error": round(float(errors.mean()), 2),
        "bias": round(float((pred - true).mean()), 2),
    }


def read_counts_csv(csv_path: str | Path) -> list[tuple[str, int]]:
    """(image name, true count) for every row where true_count was filled in."""

    rows = []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            value = (row.get("true_count") or "").strip()
            if value == "":
                continue
            rows.append((row["image"], int(float(value))))

    if not rows:
        raise ValueError(f"No true_count values filled in {csv_path}")
    return rows


def score_count_folder(folder: str | Path, detector) -> tuple[dict, list[dict]]:
    """Run the detector on every filled-in frame in folder/counts.csv and score the counts."""

    folder = Path(folder)
    per_frame = []

    for name, true_count in read_counts_csv(folder / "counts.csv"):
        image = cv2.imread(str(folder / name))
        if image is None:
            raise ValueError(f"Could not read image {folder / name}")
        predicted = len(detector.detect(image))
        per_frame.append({
            "image": name,
            "true_count": true_count,
            "model_count": predicted,
            "difference": predicted - true_count,
        })

    metrics = count_metrics(
        [r["true_count"] for r in per_frame],
        [r["model_count"] for r in per_frame],
    )
    return metrics, per_frame


# ============================================================
# 3. BOX ACCURACY (precision / recall / F1)
# ============================================================

def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU (overlap) between every box in a and every box in b, both xyxy."""

    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def match_boxes(predicted: np.ndarray, truth: np.ndarray, iou_threshold: float = 0.5) -> tuple[int, int, int]:
    """
    Greedy one-to-one matching, best overlaps first.
    Returns (true positives, false positives, false negatives).
    """

    predicted = np.asarray(predicted, float).reshape(-1, 4)
    truth = np.asarray(truth, float).reshape(-1, 4)
    iou = box_iou(predicted, truth)

    matched = 0
    used_pred, used_true = set(), set()
    if iou.size:
        for flat in np.argsort(-iou, axis=None):
            p, t = np.unravel_index(flat, iou.shape)
            if iou[p, t] < iou_threshold:
                break
            if p in used_pred or t in used_true:
                continue
            used_pred.add(p)
            used_true.add(t)
            matched += 1

    return matched, len(predicted) - matched, len(truth) - matched


def box_metrics(pairs: Iterable[tuple[np.ndarray, np.ndarray]], iou_threshold: float = 0.5) -> dict:
    """pairs = (predicted boxes, true boxes) for each image."""

    tp = fp = fn = 0
    for predicted, truth in pairs:
        a, b, c = match_boxes(predicted, truth, iou_threshold)
        tp, fp, fn = tp + a, fp + b, fn + c

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "found_correctly": tp,
        "false_boxes": fp,
        "missed_people": fn,
        "precision_pct": round(100 * precision, 1),
        "recall_pct": round(100 * recall, 1),
        "f1_pct": round(100 * f1, 1),
        "iou_threshold": iou_threshold,
    }


def read_yolo_labels(label_path: str | Path, width: int, height: int, person_class: int = 0) -> np.ndarray:
    """YOLO txt (class cx cy w h, all 0-1) -> pixel xyxy boxes for the person class only."""

    label_path = Path(label_path)
    if not label_path.exists():
        return np.zeros((0, 4))

    boxes = []
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5 or int(float(parts[0])) != person_class:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append([
            (cx - w / 2) * width, (cy - h / 2) * height,
            (cx + w / 2) * width, (cy + h / 2) * height,
        ])

    return np.asarray(boxes, float).reshape(-1, 4)


def score_yolo_folder(
    images_dir: str | Path,
    labels_dir: str | Path,
    detector,
    person_class: int = 0,
    iou_threshold: float = 0.5,
    progress_cb: Optional[Callable[[float], None]] = None,
) -> tuple[dict, dict, list[dict]]:
    """Box metrics + count metrics for a YOLO-format labelled folder."""

    images = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    pairs, per_image = [], []
    for number, image_path in enumerate(images, 1):
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        height, width = image.shape[:2]
        truth = read_yolo_labels(Path(labels_dir) / f"{image_path.stem}.txt", width, height, person_class)
        predicted = np.asarray(detector.detect(image).xyxy, float).reshape(-1, 4)
        pairs.append((predicted, truth))

        tp, fp, fn = match_boxes(predicted, truth, iou_threshold)
        per_image.append({
            "image": image_path.name, "true_count": len(truth), "model_count": len(predicted),
            "found": tp, "false_boxes": fp, "missed": fn,
        })
        if progress_cb:
            progress_cb(number / len(images))

    boxes = box_metrics(pairs, iou_threshold)
    counts = count_metrics([r["true_count"] for r in per_image], [r["model_count"] for r in per_image])
    return boxes, counts, per_image


# ============================================================
# 4. HOW TO READ THE RESULT
# ============================================================

def verdict(count_accuracy_pct: float) -> str:
    if count_accuracy_pct >= 90:
        return "Very good - ready for reports."
    if count_accuracy_pct >= 80:
        return "Good - fine for heatmaps; visitor counts are approximate."
    if count_accuracy_pct >= 65:
        return "Fair - try a bigger model, lower confidence or Small people mode."
    return "Poor - check the camera angle, or fine-tune the model on this store's frames."


def explain_bias(bias: float) -> str:
    if bias <= -0.5:
        return "The model MISSES people. Try lower confidence, a bigger model or Small people mode."
    if bias >= 0.5:
        return "The model counts EXTRA people (false boxes). Try a higher confidence."
    return "No strong lean towards missing or extra people."


# ============================================================
# 5. COMMAND LINE
# ============================================================

def _print_table(title: str, metrics: dict) -> None:
    print(f"\n{title}")
    for key, value in metrics.items():
        print(f"  {key:<20} {value}")


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Optional[list[str]] = None) -> None:

    parser = argparse.ArgumentParser(description="Check how accurate the people detector is.")
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract", help="Save sample frames + counts.csv to fill in")
    extract.add_argument("video")
    extract.add_argument("--frames", type=int, default=30)
    extract.add_argument("--out", default="accuracy_test")

    def model_options(p):
        p.add_argument("--model", default="nano", choices=["nano", "small", "medium", "large"])
        p.add_argument("--conf", type=float, default=0.4)
        p.add_argument("--small-people", action="store_true")

    score = sub.add_parser("score", help="Score counts.csv in a folder")
    score.add_argument("folder")
    model_options(score)

    yolo = sub.add_parser("score-yolo", help="Precision/recall on YOLO-labelled images")
    yolo.add_argument("images")
    yolo.add_argument("labels")
    yolo.add_argument("--person-class", type=int, default=0)
    yolo.add_argument("--iou", type=float, default=0.5)
    model_options(yolo)

    args = parser.parse_args(argv)

    if args.command == "extract":
        path = export_frames(args.video, args.out, args.frames)
        print(f"Saved frames and {path}")
        print("Open counts.csv, type the real number of people in true_count, save, then run 'score'.")
        return

    from crowd_heatmap import PersonDetector
    detector = PersonDetector(size=args.model, threshold=args.conf, small_people=args.small_people)
    print(f"Model: {args.model}, confidence {args.conf}, running on {detector.mode}")

    if args.command == "score":
        metrics, rows = score_count_folder(args.folder, detector)
        _write_rows(Path(args.folder) / "results.csv", rows)
    else:
        boxes, metrics, rows = score_yolo_folder(
            args.images, args.labels, detector, args.person_class, args.iou,
        )
        _print_table("Box accuracy", boxes)
        _write_rows(Path(args.images).parent / "results.csv", rows)

    _print_table("Count accuracy", metrics)
    print(f"\nVerdict: {verdict(metrics['count_accuracy_pct'])}")
    print(explain_bias(metrics["bias"]))


if __name__ == "__main__":
    main()
