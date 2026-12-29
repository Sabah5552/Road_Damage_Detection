"""Builds notebooks/road_damage_colab.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Road Damage Detection for Bangladesh: training and evaluation

**Run this on Google Colab with a GPU:** *Runtime → Change runtime type → T4 GPU*.

What this notebook does:
1. Downloads **RDD2022** (India, plus part of Japan) and converts it to YOLO format
2. Explores the data (charts go into your Coursera report)
3. Trains **three model variations**: A (YOLOv8n, India), B (YOLOv8s, India), C (YOLOv8s, India + Japan)
4. Tests each one on India's test images **and** on your own Bangladesh photos
5. Saves the comparison table, charts and the best model to your Google Drive

Everything is saved to Drive, so if Colab disconnects you can just run the cells again: training resumes where it stopped.
""")

md("## 1. Setup")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount('/content/drive')

import os, pathlib
WORK = pathlib.Path('/content/drive/MyDrive/road_damage')   # everything you keep goes here
RESULTS = WORK / 'results'; RUNS = WORK / 'runs'
for p in (RESULTS, RUNS, WORK / 'bd_test'): p.mkdir(parents=True, exist_ok=True)
print('Saving to', WORK)
""")
code("!pip -q install ultralytics\n!mkdir -p /content/repo/src && touch /content/repo/src/__init__.py")
code("%%writefile /content/repo/src/prepare_data.py\n" + open("src/prepare_data.py").read())
code("%%writefile /content/repo/src/severity.py\n" + open("src/severity.py").read())
code("""
import sys; sys.path.insert(0, '/content/repo')
from src.prepare_data import build, write_yaml, CLASS_NAMES
from src.severity import READABLE
print('Ready:', CLASS_NAMES)
""")

md("""
## 2. Download RDD2022 (India ≈ 500 MB, Japan ≈ 1 GB)
Takes a few minutes. Data goes on Colab's fast local disk, not Drive.
""")
code("""
BASE = 'https://bigdatacup.s3.ap-northeast-1.amazonaws.com/2022/CRDDC2022/RDD2022/Country_Specific_Data_CRDDC2022'
DATA = pathlib.Path('/content/data'); DATA.mkdir(exist_ok=True)
%cd /content/data
for country in ('India', 'Japan'):
    if not pathlib.Path(f'RDD2022_{country}').exists():
        !wget -q --show-progress {BASE}/RDD2022_{country}.zip
        !unzip -q RDD2022_{country}.zip -d RDD2022_{country} && rm RDD2022_{country}.zip
!find /content/data -maxdepth 4 -type d | head -20
""")

md("""
## 3. Convert to YOLO format and split
RDD2022's official test images have no labels, so the labelled India images are split 70 / 15 / 15
into train / validation / test. For Model C, 3,000 Japanese images are added to **training only**,
so all models are tested on exactly the same India test images.
""")
code("""
YOLO_DIR = pathlib.Path('/content/yolo')
india = build(DATA / 'RDD2022_India', YOLO_DIR / 'india', prefix='in')
japan = build(DATA / 'RDD2022_Japan', YOLO_DIR / 'japan', prefix='jp', max_images=3000, only_train=True)
print('India images:', india['n_images'], ' Japan images used:', japan['n_images'])

I = YOLO_DIR / 'india'
write_yaml(YOLO_DIR / 'india.yaml', [I / 'train/images'], I / 'val/images', I / 'test/images')
write_yaml(YOLO_DIR / 'india_japan.yaml', [I / 'train/images', YOLO_DIR / 'japan/train/images'],
           I / 'val/images', I / 'test/images')
""")

md("## 4. Explore the data")
code("""
import pandas as pd, matplotlib.pyplot as plt, numpy as np
rows = [{'split': s, 'class': f'{c} {READABLE[c]}', 'boxes': india[s].get(c, 0)}
        for s in ('train', 'val', 'test') for c in CLASS_NAMES]
counts = pd.DataFrame(rows).pivot(index='class', columns='split', values='boxes')[['train', 'val', 'test']]
display(counts)
counts.to_csv(RESULTS / 'class_counts.csv')
ax = counts.plot.barh(figsize=(8, 4), title='Damage boxes per class (RDD2022 India)')
ax.set_xlabel('number of boxes'); plt.tight_layout(); plt.savefig(RESULTS / 'class_counts.png', dpi=150); plt.show()
""")
code("""
# Boxes per image and box size: small boxes are harder to detect
per_img, areas = [], []
for f in (I / 'train/labels').glob('*.txt'):
    lines = [l.split() for l in f.read_text().splitlines() if l.strip()]
    per_img.append(len(lines))
    areas += [float(l[3]) * float(l[4]) * 100 for l in lines]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].hist(per_img, bins=range(0, 15)); ax[0].set_title('Damage boxes per image'); ax[0].set_xlabel('boxes')
ax[1].hist(areas, bins=50, range=(0, 20)); ax[1].set_title('Box size (% of image)'); ax[1].set_xlabel('% of image')
plt.tight_layout(); plt.savefig(RESULTS / 'box_stats.png', dpi=150); plt.show()
print(f'Images with no damage: {sum(n == 0 for n in per_img)} of {len(per_img)}')
print(f'Median box size: {np.median(areas):.2f}% of the image')
""")

md("""
## 5. Train three model variations
Each cell trains one model. Rough times on a free T4 GPU: **A ≈ 30 min, B ≈ 45 min, C ≈ 1 h**.
If Colab disconnects: run cells 1 and 3 again, then the same training cell. It resumes automatically.
""")
code("""
from ultralytics import YOLO
EPOCHS, IMGSZ, BATCH = 30, 640, 16

import torch

def train(name, weights, data):
    last = RUNS / name / 'weights/last.pt'
    if last.exists():
        if torch.load(last, weights_only=False, map_location='cpu').get('epoch') == -1:
            print(name, 'already finished: skipping'); return
        print('Resuming', name); YOLO(str(last)).train(resume=True); return
    YOLO(weights).train(data=str(data), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, project=str(RUNS),
                        name=name, exist_ok=True, patience=10, seed=42, plots=True)
""")
code("train('A_yolov8n_india', 'yolov8n.pt', YOLO_DIR / 'india.yaml')")
code("train('B_yolov8s_india', 'yolov8s.pt', YOLO_DIR / 'india.yaml')")
code("train('C_yolov8s_india_japan', 'yolov8s.pt', YOLO_DIR / 'india_japan.yaml')")

md("""
## 6. Your Bangladesh test set
Label your Bangladeshi road photos in **Roboflow** with exactly these class names: `D00`, `D10`, `D20`, `D40`.
Export as **YOLOv8**, and put the `images/` and `labels/` folders in
**My Drive → road_damage → bd_test**. Then run this cell.
""")
code("""
BD = WORK / 'bd_test'
has_bd = (BD / 'images').exists() and any((BD / 'images').iterdir())
if has_bd:
    write_yaml(YOLO_DIR / 'bd.yaml', [BD / 'images'], BD / 'images', BD / 'images')
    print('Bangladesh test images:', len(list((BD / 'images').iterdir())))
else:
    print('No Bangladesh photos yet: the comparison will use India only for now.')
""")

md("## 7. Compare the three models")
code("""
MODELS = {'A: YOLOv8n, India': 'A_yolov8n_india', 'B: YOLOv8s, India': 'B_yolov8s_india',
          'C: YOLOv8s, India + Japan': 'C_yolov8s_india_japan'}

def evaluate(weights, data):
    m = YOLO(str(weights)).val(data=str(data), split='test', imgsz=IMGSZ, batch=BATCH, plots=False, verbose=False)
    per_class = {CLASS_NAMES[i]: float(m.box.ap50[k]) for k, i in enumerate(m.box.ap_class_index)}
    return m.box.map50, m.box.map, per_class, m.speed['inference']

rows, per_class_rows = [], []
for label, run in MODELS.items():
    w = RUNS / run / 'weights/best.pt'
    if not w.exists(): print('Not trained yet:', label); continue
    params = sum(p.numel() for p in YOLO(str(w)).model.parameters()) / 1e6
    m50, m5095, pc, ms = evaluate(w, YOLO_DIR / 'india.yaml')
    row = {'Model': label, 'Parameters (M)': round(params, 1), 'mAP50 India': round(m50, 3),
           'mAP50-95 India': round(m5095, 3), 'Speed (ms/image)': round(ms, 1)}
    if has_bd:
        b50, _, _, _ = evaluate(w, YOLO_DIR / 'bd.yaml')
        row['mAP50 Bangladesh'] = round(b50, 3)
        row['Drop India→Bangladesh'] = f'{(m50 - b50) / m50:.0%}' if m50 else ''
    rows.append(row)
    per_class_rows += [{'Model': label, 'Class': f'{c} {READABLE[c]}', 'AP50': round(v, 3)} for c, v in pc.items()]

table = pd.DataFrame(rows); display(table)
table.to_csv(RESULTS / 'model_comparison.csv', index=False)
pcdf = pd.DataFrame(per_class_rows); pcdf.to_csv(RESULTS / 'per_class_ap.csv', index=False)
""")
code("""
ax = table.set_index('Model')[['mAP50 India', 'mAP50-95 India']].plot.bar(figsize=(8, 4), rot=0, title='Accuracy on India test images')
ax.set_ylabel('mAP'); plt.tight_layout(); plt.savefig(RESULTS / 'map_comparison.png', dpi=150); plt.show()

ax = pcdf.pivot(index='Class', columns='Model', values='AP50').plot.barh(figsize=(8, 4.5), title='AP50 by damage type (India test)')
ax.set_xlabel('AP50'); plt.tight_layout(); plt.savefig(RESULTS / 'per_class_ap.png', dpi=150); plt.show()

if has_bd:
    ax = table.set_index('Model')[['mAP50 India', 'mAP50 Bangladesh']].plot.bar(figsize=(8, 4), rot=0,
        title='Does a model trained on Indian roads work in Bangladesh?')
    ax.set_ylabel('mAP50'); plt.tight_layout(); plt.savefig(RESULTS / 'india_vs_bangladesh.png', dpi=150); plt.show()
""")

md("""
## 8. Look at the mistakes (for the report's findings and limitations)
Saves predictions on your Bangladesh photos (or the India test set) so you can see what the model misses.
""")
code("""
BEST_RUN = 'B_yolov8s_india'   # change to the model you recommend
src = (BD / 'images') if has_bd else (I / 'test/images')
YOLO(str(RUNS / BEST_RUN / 'weights/best.pt')).predict(source=str(src), conf=0.25, save=True,
    project=str(RESULTS), name='predictions', exist_ok=True, max_det=50, verbose=False)
print('Saved to', RESULTS / 'predictions', '- open a few and note what goes wrong.')
""")

md("## 9. Export the recommended model for the Streamlit app")
code("""
import shutil
shutil.copy(RUNS / BEST_RUN / 'weights/best.pt', WORK / 'best.pt')
print('Download My Drive → road_damage → best.pt and put it in the repo at models/best.pt')
print('Also copy the results/ folder (CSVs and PNGs) into the repo.')
""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, "notebooks/road_damage_colab.ipynb")
print("ok", len(C), "cells")
