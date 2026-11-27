#!/usr/bin/env bash
# Milestone 4 - YOLO training on IDD, lab workstation C3 (RTX 3060 12 GB).
# Run from ~/dhwani/IndianRoadAI with the venv active:
#     bash m4_train.sh s640      # main model: YOLO11-s, 640 px   (~8-10 h)
#     bash m4_train.sh m640      # comparison: YOLO11-m, 640 px   (~1 day)
#     bash m4_train.sh s960      # comparison: YOLO11-s, 960 px   (small/far objects)
#     bash m4_train.sh quick     # 5k-image, 5-epoch pipeline check (~20 min)
# Training runs in the background (nohup), so it survives a TeamViewer disconnect.
# Watch progress:  tail -f logs/train_<name>.log      (Ctrl+C stops watching, not training)
# Resume after a crash/restart:  yolo detect train resume model=runs/idd_<name>/weights/last.pt

set -e
DATA=data/idd_yolo/idd.yaml
COMMON="data=$DATA epochs=50 patience=10 workers=6 device=0 project=runs exist_ok=False plots=True seed=0"
mkdir -p logs

case "$1" in
  quick) ARGS="model=yolo11s.pt imgsz=640 batch=32 epochs=5 fraction=0.17 name=idd_quick" ;;
  s640)  ARGS="model=yolo11s.pt imgsz=640 batch=32 name=idd_s640" ;;
  m640)  ARGS="model=yolo11m.pt imgsz=640 batch=16 name=idd_m640" ;;
  s960)  ARGS="model=yolo11s.pt imgsz=960 batch=12 name=idd_s960" ;;
  *) echo "usage: bash m4_train.sh {quick|s640|m640|s960}"; exit 1 ;;
esac

[ -f "$DATA" ] || { echo "Missing $DATA - unpack idd_yolo.tar into data/ first"; exit 1; }
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

if [ "$1" = "quick" ]; then
  yolo detect train $COMMON $ARGS 2>&1 | tee logs/train_quick.log
else
  nohup yolo detect train $COMMON $ARGS > logs/train_$1.log 2>&1 &
  echo "Started run '$1' in background (PID $!). Log: logs/train_$1.log"
  echo "Results will be in runs/idd_$1/  (best model: runs/idd_$1/weights/best.pt)"
fi
