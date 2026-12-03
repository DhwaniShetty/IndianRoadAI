#!/usr/bin/env bash
# Runs automatically AFTER the YOLO training + evaluation chain finishes.
# Start it once, in the background:
#     nohup bash after_training.sh > logs/after_training.log 2>&1 &
# Monday: copy results_for_monday.tar to the pendrive.
cd "$(dirname "$0")"
source .venv/bin/activate

RUN=runs/idd_s640_v2
echo "$(date +%T) waiting for training + evaluation to finish..."
while pgrep -f "name=idd_s640_v2" > /dev/null || pgrep -f "m5_evaluate.py" > /dev/null; do
  sleep 120
done
echo "$(date +%T) training finished"

if [ ! -f "$RUN/weights/best.pt" ]; then
  echo "No $RUN/weights/best.pt - training did not finish. Stopping."
  exit 1
fi

# M6 + M7 demo with the IDD-trained model on 3 college clips (start, middle, end of the drive)
CLIPS=($(ls data/college_videos/*.TS | sort))
N=${#CLIPS[@]}
for i in 0 $((N / 2)) $((N - 1)); do
  echo "$(date +%T) M6 on ${CLIPS[$i]}"
  nice -n 10 python m6_track_risk.py --model "$RUN/weights/best.pt" --source "${CLIPS[$i]}" \
       --out results/m6_idd --device 0 --hfov 120
done

# GPS speed / route
nice -n 10 python gps_speed.py --videos data/college_videos --out results/gps

# Pack everything needed for the Monday review (small files only)
tar -cf results_for_monday.tar \
    "$RUN/results.png" "$RUN/results.csv" "$RUN/confusion_matrix_normalized.png" \
    "$RUN/BoxPR_curve.png" "$RUN/BoxF1_curve.png" "$RUN/val_batch0_pred.jpg" "$RUN/val_batch0_labels.jpg" \
    results/m5_s640 results/m6_idd results/gps 2>/dev/null
ls -lh results_for_monday.tar
echo "$(date +%T) ALL DONE"
