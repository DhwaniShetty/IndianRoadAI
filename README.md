# IndianRoadAI

**Deep Learning-Based Road Scene Understanding and Risk-Aware Decision-Making for Autonomous Driving in Indian Road Environments**

Winter Vacation Internship 2026 · Pillai College of Engineering
**Author:** Dhwani Shetty · **Guides:** Dr Amey Marathe, Ameya Nijasure

---

## What this project does

A camera-based system that watches road video from a car and:

1. **Detects** road users: cars, buses, trucks, autorickshaws, motorcycles, riders, pedestrians, animals, traffic signs and lights
2. **Tracks** each object across frames
3. **Estimates risk** from approximate distance, Time-to-Collision (TTC) and object type
4. **Decides**: Low / Medium / High risk → **Maintain Speed / Slow Down / Stop**, with the reason and driver recommendations in a live panel
5. **Follows the road**: a driving path from road segmentation that bends with the road
6. **Sees obstacles with no class** (walls, pillars, barriers) through optical-flow time-to-contact

Everything is trained and tested for **Indian roads**: dense mixed traffic, two-wheelers, autorickshaws, animals, pedestrians crossing anywhere, and roads without lane markings.

```
Camera frame → Detection (YOLO11-s, 960 px) → Tracking (ByteTrack) → Road path (SegFormer) + free-space TTC → Risk → Decision + recommendations
```

---

## Progress

| # | Milestone | Status |
|---|---|---|
| 1 | Dataset understanding & preparation | ✅ Done |
| 2 | Preprocessing (Python, NumPy, Pandas, OpenCV) | ✅ Done |
| 3 | PyTorch & GPU environment (RTX 3060) | ✅ Done |
| 4 | Object detection model | ✅ Done (HOG+SVM baseline, 3 YOLO models) |
| 5 | Evaluation & error analysis | ✅ Done (IDD test + hand-labelled college frames) |
| 6 | Object tracking & risk estimation | ✅ Done |
| 7 | Risk-aware decision-making | ✅ Done (live panel, road-following path, free-space TTC) |
| 8 | Integration, benchmarking & documentation | 🔄 Final report and benchmarks |

---

## Dataset: Indian Driving Dataset (IDD Detection)

Source: IIIT Hyderabad, [INSAAN portal](https://insaan.iiit.ac.in/). Real driving scenes from Indian cities. *The dataset is not included in this repository.*

**After cleaning (Milestone 2):**

| | |
|---|---|
| Images | 41,794 labelled (46,659 total; official test split has no public labels) |
| Objects | 507,202 |
| Classes | 12 (caravan, train and trailer merged into *vehicle fallback*: under 150 examples each) |
| Split | train 28,918 · val 2,651 · test 10,225 images |
| Fixes | 262 boxes corrected (outside image / swapped corners), 374 boxes under 4 px removed |

The official val split is used as the **test set**. A new val split (~10% of train) is taken **by drive sequence**, so near-identical frames never appear in both train and val.

### What makes Indian roads different (from the dataset)

| Statistic | Value |
|---|---|
| Two-wheelers + riders | **40.3%** of all objects |
| Vulnerable road users (person, rider, bicycle, animal) | **38.5%** of all objects |
| Images with an autorickshaw | **34.4%** |
| Images with a pedestrian | **52.0%** |
| Images with an animal on/near the road | **5.0%** |
| Average objects per image | **12.1** (max 125); **11%** of images have more than 30 |
| Small objects (< 32 px) | **43%** |
| Class imbalance | motorcycle is **33×** more frequent than bicycle |

Charts: [`results/dataset_report/`](results/dataset_report/)

---

## Results so far

### Classical ML baseline: HOG + Linear SVM (Milestone 4)

Patch classification on IDD (car, motorcycle, person, autorickshaw, background), 3,000 train and 1,000 test patches per class.

| Metric | Value |
|---|---|
| Accuracy | **68.3%** |
| Best class | autorickshaw (F1 0.75) |
| Worst class | motorcycle (F1 0.59): often confused with *person* because most IDD motorcycles carry riders |
| Speed | 0.85 ms per patch |

This only classifies already-cropped patches. Finding objects in a full frame with sliding windows needs roughly 15,000–20,000 windows (over 10 s per frame), which is why a deep detector (YOLO) is used for the real pipeline.
Details: [`results/m4_hog_svm/`](results/m4_hog_svm/)

### Deep learning: YOLO11 on IDD and on college dashcam frames

| Model | Params | IDD test mAP@50 | College mAP@50 (79 hand-labelled frames) |
|---|---|---|---|
| YOLO11-s, 640 px | 9.4 M | 0.495 | 0.266 |
| YOLO11-m, 640 px | 20.0 M | 0.548 | 0.325 |
| **YOLO11-s, 960 px** | 9.4 M | **0.576** | **0.377** |
| YOLO11-s, 960 px + fine-tune on 195 verified college frames | 9.4 M | – | 0.340 |

Higher resolution beats a bigger model on Indian roads, where many objects are small and far. Autorickshaw: 0.78 on IDD, 0.82 on college frames. Fine-tuning on labels that mostly copied the model's own output gave no gain.

### Beyond boxes

| Same 2.5-min city clip | Maintain | Slow down | Stop | Stop episodes |
|---|---|---|---|---|
| Fixed trapezoid corridor | 7.2% | 59.5% | 33.3% | 53 |
| **Road-following path** | 46.7% | 49.2% | **4.1%** | 11 |

Free-space time-to-contact (no class needed): 1.1 s facing a wall in an underground car park, 4.5 s in an open aisle; exact on synthetic zooms.

### Environments

| Environment | Maintain | Slow | Stop |
|---|---|---|---|
| Highway (college dashcam, 4K) | 95.4% | 2.3% | 2.3% |
| Underground car park (own) | 77.8% | 17.0% | 5.1% |
| City drive, 9 min (own) | 27.9% | 49.1% | 23.0% |
| Chennai city (YouTube CC) | 19.1% | 42.6% | 38.3% |

(trapezoid corridor; re-run with the road-following path in progress)

---

## Repository structure

```
IndianRoadAI/
├── Milestone 1: dataset audit
│   ├── inspect_dataset.py            dataset structure
│   ├── dataset_audit.py              overall statistics
│   ├── inspect_invalid_boxes.py      invalid / out-of-image boxes
│   ├── full_split_validation.py      split checks
│   ├── split_integrity_audit.py      split consistency
│   ├── unlisted_files_audit.py       files missing from split lists
│   ├── unlisted_pair_analysis.py
│   ├── inspect_unmatched_images.py
│   ├── visualize_annotations.py      draw boxes on images
│   └── verify_setup.py               environment check
├── Milestone 2: preprocessing
│   ├── m2_clean.py                   fix/drop bad boxes, lock train/val/test splits
│   ├── m2_prepare.py                 resize, VOC → YOLO, merge rare classes, visual check, mean/std
│   └── dataset_report.py             class charts + Indian-road statistics
├── Milestone 4: detection
│   ├── m4_baseline_hog_svm.py        classical ML baseline (HOG written in NumPy)
│   └── m4_train.sh                   YOLO training runs on the GPU workstation
├── Milestone 5: evaluation
│   ├── m5_evaluate.py                mAP / P / R per class + error analysis (size, crowding, worst images)
│   └── extract_frames.py             college road video → frames for labeling (CVAT)
├── Milestones 6 + 7: tracking, risk, decision
│   ├── m6_track_risk.py              ByteTrack + distance + TTC + Low/Medium/High → action
│   ├── live_risk.py                  live panel: decision, reasons, recommendations, risk timeline
│   ├── road_path.py                  SegFormer road mask → road-following ego path
│   ├── free_ttc.py                   class-agnostic time-to-contact (optical flow expansion)
│   ├── stop_audit.py                 sample stop episodes and score them real / false alarm
│   ├── prepare_finetune.py           college frames (CVAT) + IDD slice → fine-tune set
│   └── gps_speed.py                  NMEA GPS → speed profile and route
└── results/                          reports and charts
```

---

## How to run

**Setup**
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux: source .venv/bin/activate
pip install torch torchvision ultralytics opencv-python pandas matplotlib scikit-learn pillow
```

**1. Clean the data and convert it to YOLO format** (CPU)
```bash
python m2_clean.py   --root data/idd-detection/IDD_Detection --out data/idd_m2
python m2_prepare.py --root data/idd-detection/IDD_Detection --m2 data/idd_m2 --out data/idd_yolo \
                     --merge "caravan,train,trailer=vehicle fallback"
python dataset_report.py --data data/idd_yolo --out results/dataset_report
```

**2. Classical baseline** (CPU)
```bash
python m4_baseline_hog_svm.py --root data/idd-detection/IDD_Detection --m2 data/idd_m2 --out results/m4_hog_svm
```

**3. Train YOLO** (GPU, Linux)
```bash
bash m4_train.sh quick    # 20-minute pipeline check
bash m4_train.sh s640     # main model
```

**4. Evaluate**
```bash
python m5_evaluate.py --weights runs/idd_s640/weights/best.pt --out results/m5_s640
```

**5. Tracking + risk + decision on a video**
```bash
python m6_track_risk.py --model runs/idd_s640/weights/best.pt --source road.mp4 --out results/m6 --device 0
```

**6. Live risk panel with the road-following path** (main demo)
```bash
pip install transformers   # once, for SegFormer
python live_risk.py --source road.mp4 --model runs/idd_s960/weights/best.pt --imgsz 960 --road-seg
# --no-window to only save results/live_risk/<clip>_live.mp4 ; SPACE pause, S screenshot, Q quit
```

**7. Free-space time-to-contact alone**
```bash
python free_ttc.py --selftest
python free_ttc.py --source parking.mp4
```

**8. Audit stop alerts**
```bash
python stop_audit.py --video results/live_risk/road_live.mp4 --name roadpath
python stop_audit.py --score results/stop_audit/roadpath_episodes.csv --marks "1y 2n 3y"
```

---

## Risk logic (Milestones 6–7)

| | Rule |
|---|---|
| Distance | Pinhole camera model: `d = f × real_height / box_height` (single camera, approximate) |
| TTC | From how fast an object's box grows: `TTC = h / (dh/dt)`, fitted over the last 10 frames |
| Corridor | Only objects on the road-following path (or, as fallback, a perspective trapezoid) count; a track must be seen in 6 of the last 10 frames |
| Free space | Optical-flow time-to-contact for any obstacle: HIGH < 1.0 s, MEDIUM < 2.0 s |
| HIGH → STOP | TTC < 1.5 s or distance < 4 m |
| MEDIUM → SLOW DOWN | TTC < 3 s or distance < 15 m |
| LOW → MAINTAIN SPEED | otherwise |
| Indian adaptation | Pedestrians, riders, bicycles and animals use 1.5× thresholds (more caution) |

All thresholds are command-line arguments, so they can be tuned and reported.

---

## Hardware

| | |
|---|---|
| Preprocessing, baseline | ASUS Vivobook (Windows, CPU) |
| Training | Lab workstation C3: AMD Ryzen 5 5600, RTX 3060 12 GB, 32 GB RAM, Ubuntu 22.04 |
| Software | Python 3.12, PyTorch 2.15 + CUDA 13, Ultralytics 8.4, OpenCV, scikit-learn |

---

## References

- Varma et al. (2019). *IDD: A Dataset for Exploring Problems of Autonomous Navigation in Unconstrained Environments.* WACV.
- Dokania et al. (2023). *IDD-3D: Indian Driving Dataset for 3D Unstructured Road Scenes.* WACV.
- Redmon et al. (2016). *You Only Look Once: Unified, Real-Time Object Detection.* CVPR.
- Zhang et al. (2022). *ByteTrack: Multi-Object Tracking by Associating Every Detection Box.* ECCV.
- Lee (1976). *A theory of visual control of braking based on information about time-to-collision.* Perception.
- Lefèvre, Vasquez & Laugier (2014). *A survey on motion prediction and risk assessment for intelligent vehicles.* ROBOMECH Journal.
- Dalal & Triggs (2005). *Histograms of Oriented Gradients for Human Detection.* CVPR.
- Xie et al. (2021). *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS.
- Cordts et al. (2016). *The Cityscapes Dataset for Semantic Urban Scene Understanding.* CVPR.
- Lucas & Kanade (1981). *An Iterative Image Registration Technique with an Application to Stereo Vision.* IJCAI.
