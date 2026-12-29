# Road Damage Detection & Automated Condition Assessment for Bangladesh

**Can a deep-learning model trained on roads in one country find potholes in another?**

This project trains YOLOv8 object detectors to find four types of road damage, scores how serious the damage is, and writes a short road condition report. The models are trained on Indian roads from the public **RDD2022** dataset and then tested on my own photos of roads in **Bangladesh**, to measure how well they transfer between countries.

> 🚧 **Status:** models trained and compared on Indian roads. **Next:** testing on my own photos of Bangladeshi roads (being collected now).

![Python](https://img.shields.io/badge/Python-3.10+-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C) ![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B)

## Why it matters
Road damage in Bangladesh is mostly found by manual inspection, which is slow and costly. A model that works on ordinary phone or dashcam photos could help city corporations and road agencies find and prioritise repairs cheaply.

## Pipeline
```
Road photo → YOLOv8 detection (4 damage types) → Severity scoring → Condition report → Streamlit dashboard
```

## Data
- **Training:** [RDD2022](https://github.com/sekilab/RoadDamageDetector), India subset (plus 3,000 Japanese images for Model C). Labelled images are split 70 / 15 / 15 into train / validation / test.
- **Bangladesh test set:** my own photos of Bangladeshi roads, labelled with the same four classes.

| Code | Damage type |
|---|---|
| D00 | Longitudinal crack |
| D10 | Transverse crack |
| D20 | Alligator crack |
| D40 | Pothole |

## Three model variations
| Model | Architecture | Training data | Question |
|---|---|---|---|
| A | YOLOv8n (small) | India | Could it run on a phone? |
| B | YOLOv8s (larger) | India | How much does a bigger model help? |
| C | YOLOv8s | India + Japan | Does more (foreign) data help in Bangladesh? |

## Results
All three models were trained for 30 epochs with identical settings (COCO pre-trained weights, 640 × 640 images, batch 16, seed 42, Tesla T4 GPU). Figures are on the validation set (1,155 Indian images, 1,032 defects), the same images for every model.

| Model | mAP50 | mAP50-95 | Precision | Recall | Speed (ms/image) |
|---|---|---|---|---|---|
| A: YOLOv8n, India | 0.286 | 0.126 | 0.597 | 0.295 | **2.7** |
| B: YOLOv8s, India | 0.286 | 0.122 | 0.597 | 0.291 | 5.9 |
| C: YOLOv8s, India + Japan | **0.314** | **0.139** | 0.359 | **0.326** | 6.0 |

**AP50 by damage type**

| Damage | A | B | C |
|---|---|---|---|
| D00 Longitudinal crack | 0.221 | 0.206 | **0.285** |
| D10 Transverse crack | 0.010 | 0.003 | 0.004 |
| D20 Alligator crack | 0.539 | 0.526 | **0.555** |
| D40 Pothole | 0.372 | 0.410 | **0.413** |

### Key findings
1. **More diverse data helped; a bigger model did not.** Making the model 3.6× larger (A → B) left mAP50 unchanged at 0.286. Keeping B's architecture but adding 3,000 Japanese images (B → C) raised mAP50 by about 10%, to 0.314. The models are limited by their training data, not their size.
2. **The extra data helped most on thin cracks:** longitudinal cracks improved from 0.206 to 0.285 AP50 (+38%).
3. **Transverse cracks are still not detected** by any model: they make up only 1.3% of defects (13 in the validation set). Fixing this needs targeted data for that class.
4. **The most dangerous damage is detected best:** alligator cracks and potholes are the strongest classes for every model.
5. **Trade-off:** C finds more damage (recall 0.326) but with more false alarms (precision 0.359), while A and B are precise but miss most defects.

**Bangladesh test:** in progress. The key question is how much accuracy drops when a model trained on Indian roads sees Bangladeshi roads.

## Severity scoring
Each defect scores **type weight × size factor**:
- Type weight: pothole 3, alligator crack 2, other cracks 1
- Size (box as % of the image): up to 1% small (×1), up to 5% medium (×2), larger (×3)

The total gives the condition: **0 Good · up to 3 Fair · up to 8 Poor · above 8 Severe**. These thresholds are design choices for this project, not an engineering standard.

Example report:
```
Road Condition Report: Mirpur Road, Dhaka

3 defects detected: 2 potholes and 1 longitudinal crack.
The largest is a pothole covering about 9.8% of the image.
1 of them is large.
Overall condition: Severe (severity score 14).
Recommendation: Urgent repair recommended. Consider warning drivers.
```

## Run it
**Train (free GPU):** open `notebooks/road_damage_colab.ipynb` in Google Colab and run the cells in order.

**App:**
```bash
pip install -r requirements.txt
# put the trained model at models/best.pt
streamlit run app.py
```

## Repository
```
app.py                          Streamlit app
src/prepare_data.py             RDD2022 (Pascal VOC) → YOLO format, splits
src/severity.py                 Severity scoring and report text
notebooks/road_damage_colab.ipynb  Data prep, training, evaluation (Colab)
results/                        Comparison tables and charts
models/                         Trained weights (best.pt)
```

## Limitations and next steps
- **Not yet tested on Bangladeshi roads:** a local test set is being collected and labelled.
- **Severe class imbalance** (transverse cracks are 1.3% of defects) and **short training** (30 epochs; Model A was still improving).
- **Single train/validation/test split**, so small differences between models are within normal variation.
- **Next:** measure the India → Bangladesh transfer gap, fine-tune on local photos, add transverse-crack examples, train longer, train YOLOv8n on the combined data for phones, and map GPS-tagged detections.

## Credits
RDD2022: Arya, D. et al. *RDD2022: A multi-national image dataset for automatic road damage detection.* Geoscience Data Journal, 2024.

Built by **Sabah Azrin Karim** · [Portfolio](https://sabahkarim.vercel.app) · [GitHub](https://github.com/Sabah5552)
