#!/bin/bash
# Запуск SpatialVLA на bridge задачах

cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

echo "🚀 Запуск SpatialVLA на bridge задаче..."
echo "Модель: IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge"
echo "Задача: PutCarrotOnPlateInScene-v0"
echo ""

# Очистка GPU памяти
python -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')" 2>/dev/null

# Запуск тестового скрипта
python test_spatialvla_bridge.py

echo ""
echo "✅ Готово! Видео сохранено в: results_spatialvla_bridge_test/"

