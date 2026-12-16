# Crowd Heatmap – How to run (Windows PowerShell)

## New files
| File | What it does |
|---|---|
| `crowd_heatmap.py` | The AI part: finds people (RF-DETR), tracks them, builds the heatmap, timeline and zone stats |
| `crowd_page.py` | Cameras/recordings database, upload form, single-recording view |
| `store_report.py` | Combines cameras + a time range into one report, makes the PDF |
| `store_pages.py` | Store Dashboard, Cameras & Uploads, Heatmap Report pages |
| `accuracy_check.py` | Measures detector accuracy (count accuracy, precision/recall/F1); also a command-line tool |
| `accuracy_page.py` | Accuracy Check page |
| `app.py` | Grouped sidebar (Employee Attendance / Store Analytics / Settings) + the store pages |
| `tests/` | 54 tests (no AI model needed) |
| `requirements-heatmap.txt` | Extra packages |
| `.gitignore` | Keeps generated reports out of GitHub |

## 1. Go to the project folder
```powershell
cd "C:\path\to\vision-bridge"
```

## 2. Install PyTorch for your NVIDIA GPU (do this FIRST)
Without this step, the model runs on the CPU and is very slow.
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
Check the GPU is found (should print `True`):
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## 3. Install the heatmap packages
```powershell
pip install -r requirements-heatmap.txt
```

## 4. Run the tests
```powershell
python -m pytest tests -v
```
Expected: `54 passed`.

## 5. Start the dashboard
```powershell
streamlit run app.py
```
In the sidebar under **Store Analytics**:

1. **Cameras & Uploads**
   - Add each camera once (e.g. Entrance, Aisle 3, Checkout).
   - Upload a recording: choose the camera, the **date and start time** of the recording, then **Analyse recording**.
   - Optional zones, one per line, in % of the frame (left, top, right, bottom):
     ```
     Entrance: 0, 0, 30, 40
     Checkout: 60, 70, 100, 100
     ```
2. **Heatmap Report**
   - Pick a day, **From / To** time and cameras -> combined numbers, a heatmap per camera,
     visitors per hour, camera table.
   - Heatmap type: by people number, or by dwell time (where people stop).
   - **Download PDF report**.
3. **Store Dashboard** - quick summary of the latest day.

Speed tips:
- "Frames to check per second" 1-2 is enough for heatmaps.
- Leave "annotated video" off unless you need it.
- Model "nano" is fastest. The page shows if it runs on the GPU.
- Results are saved in `reports/crowd/` (not uploaded to GitHub).

## Top-view or far cameras (people look small)

- Tick **Small people mode** before analysing (about 4-6x slower)
- Confidence: **0.3**
- Model size: **small** or **medium**

## Check accuracy

In the dashboard: **Store Analytics > Accuracy Check**
- Quick check: upload a store video, type the real number of people in each sample frame, click Calculate accuracy
- Labelled dataset: upload a YOLO zip (e.g. Roboflow export) for precision / recall / F1

Or in PowerShell:

```powershell
python accuracy_check.py extract store.mp4 --frames 30 --out accuracy_test
# open accuracy_test\counts.csv in Excel, fill true_count, save
python accuracy_check.py score accuracy_test --model small --conf 0.3
```

## 6. Upload to GitHub
```powershell
git add crowd_heatmap.py crowd_page.py store_report.py store_pages.py app.py tests requirements-heatmap.txt .gitignore HEATMAP_GUIDE.md
git commit -m "Add supermarket crowd heatmap page"
git push
```
