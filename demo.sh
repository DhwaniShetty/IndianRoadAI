#!/bin/bash
# One-command live demo for the review.  Run on C3:  bash demo.sh
# Change these two paths if your folders are named differently.
CLIPS="${CLIPS:-data/college}"          # folder with the college dashcam .TS clips
FRAMES="${FRAMES:-data/college_frames}" # folder with extracted college frames
cd "$(dirname "$0")"
source .venv/bin/activate 2>/dev/null

echo "IndianRoadAI live demo"
echo "  1) Live video: detect + track + risk + decision (college dashcam)"
echo "  2) Images: detection and classification on college frames"
echo "  3) Images: detection on IDD test images"
read -p "Choose 1/2/3: " c
case "$c" in
  1) python live_demo.py video  --source "$CLIPS" ;;
  2) python live_demo.py images --source "$FRAMES" ;;
  3) python live_demo.py images --source data/idd_yolo/images/test ;;
  *) echo "Choose 1, 2 or 3" ;;
esac
