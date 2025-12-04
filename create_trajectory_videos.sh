#!/bin/bash
# Скрипт для создания видео с наложенными траекториями

cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

RESULTS_DIR=${1:-"./results_same_config_prompts"}
OUTPUT_DIR=${2:-"./trajectory_videos"}

echo "Creating trajectory overlay videos..."
echo "Results dir: $RESULTS_DIR"
echo "Output dir: $OUTPUT_DIR"
echo ""

python create_trajectory_overlay_video.py \
    --results-dir "$RESULTS_DIR" \
    --output-dir "$OUTPUT_DIR"

echo ""
echo "Trajectory videos created!"

