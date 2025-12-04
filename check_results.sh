#!/bin/bash
# Скрипт для проверки результатов тестирования

cd /root/workspace/SimplerEnv-OpenVLA

RESULTS_DIR=${1:-"./results_same_config_prompts"}

echo "Checking results in: $RESULTS_DIR"
echo ""

# Проверяем наличие файлов результатов
if [ -f "$RESULTS_DIR/final_results.json" ]; then
    echo "✓ Results JSON found"
    NUM_PROMPTS=$(python3 -c "import json; data=json.load(open('$RESULTS_DIR/final_results.json')); print(len(data))" 2>/dev/null || echo "?")
    echo "  Number of prompts tested: $NUM_PROMPTS"
else
    echo "✗ Results JSON not found"
fi

echo ""

# Проверяем наличие видео
VIDEO_COUNT=$(find "$RESULTS_DIR" -name "*.mp4" -type f 2>/dev/null | wc -l)
if [ "$VIDEO_COUNT" -gt 0 ]; then
    echo "✓ Found $VIDEO_COUNT video file(s)"
    echo "  Sample videos:"
    find "$RESULTS_DIR" -name "*.mp4" -type f | head -3 | while read video; do
        echo "    - $(basename "$video")"
    done
else
    echo "✗ No video files found"
    echo "  This means tests didn't complete successfully"
    echo "  Run: ./run_same_config_prompts.sh to generate videos"
fi

echo ""

# Проверяем наличие JSON с действиями
ACTIONS_COUNT=$(find "$RESULTS_DIR" -name "*_actions.json" -type f 2>/dev/null | wc -l)
if [ "$ACTIONS_COUNT" -gt 0 ]; then
    echo "✓ Found $ACTIONS_COUNT action JSON file(s)"
else
    echo "⚠️  No action JSON files found"
    echo "  These are needed for trajectory visualization"
fi

echo ""

