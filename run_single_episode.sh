#!/bin/bash

# Script to run a single episode with OpenVLA
# Usage: ./run_single_episode.sh [episode_id] [max_steps] [manual_reset_interval] [manual_reset_limit]

EPISODE_ID=${1:-0}
MAX_STEPS=${2:-120}
MANUAL_RESET_INTERVAL=${3:-40}
MANUAL_RESET_LIMIT=${4:-5}
CKPT_PATH=${5:-openvla/openvla-7b}
LOGGING_DIR=${6:-./results_openvla_single}

echo "Running single episode:"
echo "  Episode ID: $EPISODE_ID"
echo "  Max steps: $MAX_STEPS"
echo "  Manual reset interval: $MANUAL_RESET_INTERVAL (every N steps)"
echo "  Manual reset limit: $MANUAL_RESET_LIMIT (max number of resets)"
echo "  Checkpoint: $CKPT_PATH"
echo "  Logging dir: $LOGGING_DIR"

cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

# Build extra args for manual reset
extra_args=()
if [ "$MANUAL_RESET_INTERVAL" -gt 0 ]; then
  extra_args+=(--manual-reset-interval $MANUAL_RESET_INTERVAL)
fi
if [ "$MANUAL_RESET_LIMIT" -gt 0 ]; then
  extra_args+=(--manual-reset-limit $MANUAL_RESET_LIMIT)
fi

CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
  --policy-model openvla \
  --ckpt-path ${CKPT_PATH} \
  --action-ensemble-temp -0.8 \
  --logging-dir ${LOGGING_DIR} \
  --robot widowx \
  --policy-setup widowx_bridge \
  --control-freq 5 \
  --sim-freq 500 \
  --max-episode-steps ${MAX_STEPS} \
  --env-name PutCarrotOnPlateInScene-v0 \
  --scene-name bridge_table_1_v1 \
  --rgb-overlay-path ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png \
  --robot-init-x 0.147 0.147 1 \
  --robot-init-y 0.028 0.028 1 \
  --obj-variation-mode episode \
  --obj-episode-range ${EPISODE_ID} $((EPISODE_ID + 1)) \
  --robot-init-rot-quat-center 0 0 0 1 \
  --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
  --action-scale 1.0 \
  ${extra_args[@]}

