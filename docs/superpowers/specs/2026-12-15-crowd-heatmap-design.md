# Crowd Heatmap (v1) — Design

## Intent
Vision Bridge is being taken to supermarkets. Store managers want to see **where
customers crowd** and **when the store is busiest**, from their existing CCTV.
v1 must work on any store **without training** (general pretrained model), so it
can be demoed and piloted quickly.

## Goals
- New **"Crowd Heatmap"** page in the existing Streamlit dashboard (`app.py`).
- Upload a recorded video (mp4/avi/mov) -> get:
  - heatmap overlaid on a store frame (blue = quiet, red = crowded)
  - people-count-over-time chart with peak marked
  - optional zones (e.g. Entrance, Dairy, Checkout): visitors + average dwell time, CSV download
  - annotated video (boxes + track IDs) for download
- Each run saved as a report in the existing SQLite DB; past reports can be reopened.

## Non-goals (v1)
- Live camera / RTSP streams.
- Fine-tuning or the "New Store Setup" page (later versions).
- Entrance footfall line counting, staff exclusion, queue alerts (later).
- Multi-camera floor-plan mapping.

## Anti-goals
- Storing shopper faces or identities. Only positions/track IDs are kept.
- Licences that block selling the product (no AGPL code such as Ultralytics).

## Approaches considered
1. **Pretrained RF-DETR + Supervision (chosen).** Apache-2.0 / MIT, commercial-safe,
   good in crowds, no training. Needs a GPU for speed; works on CPU slowly.
2. Ultralytics YOLO `solutions.Heatmap`: fewest lines, but AGPL — blocks selling.
3. Motion heatmap (OpenCV background subtraction): no model, very fast, but counts
   anything that moves; no people counts, dwell or zones.

## Design
- `crowd_heatmap.py` — logic, no Streamlit:
  - `PersonDetector`: wraps RF-DETR, returns `supervision.Detections` filtered to
    the COCO "person" class above a confidence threshold. Model loads once.
  - `analyze_video(video_path, detector, frame_stride, zones, output_dir, progress_cb)`:
    reads every Nth frame, detects, tracks (Supervision ByteTrack), and accumulates:
    - heat grid: +1 at each person's foot point (bottom-centre of box), Gaussian-blurred
      and colour-mapped at the end;
    - timeline: people count per processed frame with its timestamp;
    - zones: unique track IDs seen in each zone and seconds each spent there.
    Writes `heatmap.png`, `annotated.mp4`, `zones.csv`, `timeline.csv`.
  - Pure helpers (`foot_points`, `accumulate_heat`, `render_heatmap`, `zone_stats`)
    are unit-tested with fake detections — no model needed in tests.
- Zones (my call): entered as rectangles in percent of frame
  (`Checkout: 60,70,100,100`), drawn on the first-frame preview. Avoids an extra
  drawing-widget dependency; can be upgraded later.
- DB: new table `crowd_reports` (id, created_at, video_name, duration_s,
  frames_processed, peak_count, peak_time_s, avg_count, unique_people, output_dir).
  Files under `reports/crowd/<report_id>/`.
- `app.py`: add "Crowd Heatmap" to the sidebar list and one page section; reuses the
  existing look.

## Left to the builder
- RF-DETR size (default: base); default stride (default: 5) and confidence (0.4).
- Exact colour map and blur radius.
