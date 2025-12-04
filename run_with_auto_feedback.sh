#!/bin/bash
# Скрипт для запуска с автоматическим фидбеком

ckpt_path=${1:-"openvla/openvla-7b"}
policy_model=${2:-"openvla"}
action_ensemble_temp=${3:-"-0.8"}
logging_dir=${4:-"./results_auto_feedback"}
gpu_id=${5:-"0"}
auto_feedback=${6:-""}  # Путь к JSON файлу с фидбеком или строка с фидбеком

MANUAL_RESET_INTERVAL=${MANUAL_RESET_INTERVAL:-20}
MANUAL_RESET_LIMIT=${MANUAL_RESET_LIMIT:-2}

extra_args=()
if [ "$MANUAL_RESET_INTERVAL" -gt 0 ]; then
  extra_args+=(--manual-reset-interval $MANUAL_RESET_INTERVAL)
fi
if [ "$MANUAL_RESET_LIMIT" -gt 0 ]; then
  extra_args+=(--manual-reset-limit $MANUAL_RESET_LIMIT)
fi

# Добавляем автоматический фидбек, если указан
if [ -n "$auto_feedback" ]; then
  extra_args+=(--auto-feedback "$auto_feedback")
fi

scene_name=bridge_table_1_v1
robot=widowx
rgb_overlay_path=ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png
robot_init_x=0.147
robot_init_y=0.028

MAX_EPISODE_STEPS=${MAX_EPISODE_STEPS:-120}

echo "Running with auto-feedback: $auto_feedback"
echo "Command: CUDA_VISIBLE_DEVICES=${gpu_id} python simpler_env/main_inference.py ${extra_args[@]} --policy-model ${policy_model} --ckpt-path ${ckpt_path} --action-ensemble-temp ${action_ensemble_temp} --logging-dir ${logging_dir} --robot ${robot} --policy-setup widowx_bridge --control-freq 5 --sim-freq 500 --max-episode-steps ${MAX_EPISODE_STEPS} --env-name PutCarrotOnPlateInScene-v0 --scene-name ${scene_name} --rgb-overlay-path ${rgb_overlay_path} --robot-init-x ${robot_init_x} ${robot_init_x} 1 --robot-init-y ${robot_init_y} ${robot_init_y} 1 --obj-variation-mode episode --obj-episode-range 0 5 --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1"

CUDA_VISIBLE_DEVICES=${gpu_id} python simpler_env/main_inference.py ${extra_args[@]} \
  --policy-model ${policy_model} \
  --ckpt-path ${ckpt_path} \
  --action-ensemble-temp ${action_ensemble_temp} \
  --logging-dir ${logging_dir} \
  --robot ${robot} \
  --policy-setup widowx_bridge \
  --control-freq 5 \
  --sim-freq 500 \
  --max-episode-steps ${MAX_EPISODE_STEPS} \
  --env-name PutCarrotOnPlateInScene-v0 \
  --scene-name ${scene_name} \
  --rgb-overlay-path ${rgb_overlay_path} \
  --robot-init-x ${robot_init_x} ${robot_init_x} 1 \
  --robot-init-y ${robot_init_y} ${robot_init_y} 1 \
  --obj-variation-mode episode \
  --obj-episode-range 0 5 \
  --robot-init-rot-quat-center 0 0 0 1 \
  --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1

