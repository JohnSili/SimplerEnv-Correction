#!/bin/bash
# Скрипт для быстрого запуска тестирования разных промптов на одной конфигурации

cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

# Параметры по умолчанию
CKPT_PATH=${1:-"openvla/openvla-7b"}
LOGGING_DIR=${2:-"./results_same_config_prompts"}
GPU_ID=${3:-"0"}
OBJ_EPISODE_ID=${4:-"0"}  # Одинаковый episode ID для всех тестов

echo "=========================================="
echo "Testing different prompts on SAME config"
echo "=========================================="
echo "Checkpoint: $CKPT_PATH"
echo "Results dir: $LOGGING_DIR"
echo "GPU: $GPU_ID"
echo "Object episode ID: $OBJ_EPISODE_ID (same for all tests)"
echo "=========================================="
echo ""

python test_same_config_different_prompts.py \
    --ckpt-path "$CKPT_PATH" \
    --logging-dir "$LOGGING_DIR" \
    --gpu-id "$GPU_ID" \
    --obj-episode-id "$OBJ_EPISODE_ID" \
    --robot-init-x 0.147 \
    --robot-init-y 0.028 \
    --manual-reset-interval 20 \
    --manual-reset-limit 2

echo ""
echo "=========================================="
echo "Testing completed!"
echo "Results saved to: $LOGGING_DIR"
echo "=========================================="

