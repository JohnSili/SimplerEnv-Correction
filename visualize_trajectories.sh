#!/bin/bash
# Скрипт для визуализации траекторий

cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

RESULTS_DIR=${1:-"./results_same_config_prompts"}
OUTPUT_DIR=${2:-"./trajectory_visualizations"}

echo "Creating trajectory visualizations..."
echo "Results dir: $RESULTS_DIR"
echo "Output dir: $OUTPUT_DIR"
echo ""

python visualize_prompt_trajectories.py \
    --results-dir "$RESULTS_DIR" \
    --output-dir "$OUTPUT_DIR"

echo ""
echo "Visualization complete!"

