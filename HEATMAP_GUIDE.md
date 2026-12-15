# Crowd Heatmap – How to run (Windows PowerShell)

## New files
| File | What it does |
|---|---|
| `crowd_heatmap.py` | The AI part: finds people (RF-DETR), tracks them, builds the heatmap, timeline and zone stats |
| `crowd_page.py` | The "Crowd Heatmap" page of the dashboard |
| `app.py` | 12 lines added: the new menu item and page |
| `tests/test_crowd_heatmap.py` | 18 tests for the heatmap maths (no AI model needed) |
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
Expected: `18 passed`.

## 5. Start the dashboard
```powershell
streamlit run app.py
```
Open **Crowd Heatmap** in the sidebar:
1. Upload a store / crowd video (mp4).
2. Optional zones, one per line, in % of the frame (left, top, right, bottom):
   ```
   Entrance: 0, 0, 30, 40
   Checkout: 60, 70, 100, 100
   ```
3. Click **Generate heatmap**. The first run downloads the model (a few hundred MB).
4. See the heatmap, people-over-time chart and zone table. Download the CSV / annotated video.
5. Old results are in the **Past reports** tab.

Tips:
- Slow? Raise "Check every Nth frame" (e.g. 10) or pick model size "small".
- Missing people? Lower "Detection confidence" to 0.3.
- Results are saved in `reports/crowd/` (not uploaded to GitHub).

## 6. Upload to GitHub
```powershell
git add crowd_heatmap.py crowd_page.py app.py tests requirements-heatmap.txt .gitignore HEATMAP_GUIDE.md
git commit -m "Add supermarket crowd heatmap page"
git push
```
