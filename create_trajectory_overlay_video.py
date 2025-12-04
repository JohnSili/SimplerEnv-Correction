#!/usr/bin/env python
"""
Создает видео с наложенными траекториями действий для визуализации стратегии VLA.

Накладывает траекторию движения робота на видео, показывая, как разные промпты
влияют на стратегию движения.

Usage:
    python create_trajectory_overlay_video.py \
        --results-dir ./results_same_config_prompts \
        --output-dir ./trajectory_videos
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def load_actions_from_json(video_path: Path) -> Tuple[List[Dict[str, Any]], List, List]:
    """Загружает действия из JSON файла."""
    actions_json_path = video_path.with_suffix("").with_suffix("_actions.json")
    
    if not actions_json_path.exists():
        return [], [], []
    
    try:
        with open(actions_json_path, 'r') as f:
            data = json.load(f)
            actions = data.get("actions", [])
            instruction_history = data.get("instruction_history", [])
            task_descriptions = data.get("task_descriptions", [])
            return actions, instruction_history, task_descriptions
    except Exception as e:
        print(f"Error loading actions from {actions_json_path}: {e}")
        return [], [], []


def find_video_files(results_dir: str, prompt_name: str) -> List[Path]:
    """Находит видео файлы для заданного промпта."""
    results_path = Path(results_dir)
    
    # Пробуем разные паттерны поиска
    patterns = [
        f"*prompt_{prompt_name}*.mp4",
        f"*{prompt_name}*.mp4",
        f"**/*prompt_{prompt_name}*/*.mp4",
        f"**/*{prompt_name}*/*.mp4",
    ]
    
    video_files = []
    for pattern in patterns:
        found = list(results_path.rglob(pattern))
        if found:
            video_files.extend(found)
            break
    
    # Если не нашли по паттерну, ищем все mp4 и фильтруем по имени
    if not video_files:
        all_videos = list(results_path.rglob("*.mp4"))
        for video in all_videos:
            if prompt_name in str(video) or f"prompt_{prompt_name}" in str(video):
                video_files.append(video)
    
    return list(set(video_files))  # Убираем дубликаты


def draw_trajectory_on_frame(
    frame: np.ndarray,
    trajectory_points: List[Tuple[float, float]],
    current_idx: int,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3
) -> np.ndarray:
    """Рисует траекторию на кадре."""
    if len(trajectory_points) < 2:
        return frame
    
    # Преобразуем координаты траектории в координаты изображения
    # Предполагаем, что траектория в метрах, нужно масштабировать
    h, w = frame.shape[:2]
    
    # Находим границы траектории
    if trajectory_points:
        xs = [p[0] for p in trajectory_points]
        ys = [p[1] for p in trajectory_points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        
        # Масштабируем и центрируем
        if x_max - x_min > 0 and y_max - y_min > 0:
            scale_x = (w * 0.6) / (x_max - x_min) if x_max != x_min else 1
            scale_y = (h * 0.6) / (y_max - y_min) if y_max != y_min else 1
            scale = min(scale_x, scale_y)
            
            center_x = w // 2
            center_y = h // 2
            
            # Рисуем траекторию до текущей точки
            for i in range(min(current_idx + 1, len(trajectory_points) - 1)):
                p1 = trajectory_points[i]
                p2 = trajectory_points[i + 1]
                
                x1 = int(center_x + p1[0] * scale * 100)  # Умножаем на 100 для метры->пиксели
                y1 = int(center_y - p1[1] * scale * 100)  # Инвертируем Y
                x2 = int(center_x + p2[0] * scale * 100)
                y2 = int(center_y - p2[1] * scale * 100)
                
                if 0 <= x1 < w and 0 <= y1 < h and 0 <= x2 < w and 0 <= y2 < h:
                    cv2.line(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Рисуем текущую точку
            if current_idx < len(trajectory_points):
                p = trajectory_points[current_idx]
                x = int(center_x + p[0] * scale * 100)
                y = int(center_y - p[1] * scale * 100)
                if 0 <= x < w and 0 <= y < h:
                    cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)  # Красная точка для текущей позиции
    
    return frame


def create_trajectory_overlay_video(
    video_path: Path,
    actions: List[Dict[str, Any]],
    output_path: Path,
    prompt_name: str,
    feedback: str
):
    """Создает видео с наложенной траекторией действий."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return
    
    # Извлекаем траекторию из действий
    trajectory_points = []
    eef_positions = []  # Позиции end-effector, если доступны
    
    for action in actions:
        if 'world_vector' in action:
            wv = action['world_vector']
            if isinstance(wv, list) and len(wv) >= 2:
                trajectory_points.append((wv[0], wv[1]))
    
    # Если нет world_vector, пытаемся использовать другие данные
    if not trajectory_points:
        for action in actions:
            if 'rotation_delta' in action:
                rd = action['rotation_delta']
                if isinstance(rd, list) and len(rd) >= 2:
                    trajectory_points.append((rd[0], rd[1]))
    
    # Получаем параметры видео
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 5
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Создаем выходное видео
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Рисуем траекторию до текущего кадра
        if trajectory_points:
            frame = draw_trajectory_on_frame(frame, trajectory_points, frame_idx)
        
        # Добавляем текст с информацией о промпте
        text_y = 30
        cv2.putText(frame, f"Prompt: {prompt_name}", (10, text_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        text_y += 30
        
        if feedback:
            feedback_short = feedback[:60] + "..." if len(feedback) > 60 else feedback
            cv2.putText(frame, f"Feedback: {feedback_short}", (10, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            text_y += 25
        
        # Показываем текущую позицию в траектории
        if trajectory_points and frame_idx < len(trajectory_points):
            point = trajectory_points[frame_idx]
            cv2.putText(frame, f"Step: {frame_idx} | X: {point[0]:.3f}, Y: {point[1]:.3f}",
                       (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        out.write(frame)
        frame_idx += 1
    
    cap.release()
    out.release()
    print(f"Trajectory overlay video saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Create trajectory overlay videos")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing test results",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for videos (default: results_dir/trajectory_videos)",
    )
    parser.add_argument(
        "--selected-prompts",
        nargs="+",
        default=None,
        help="Specific prompts to process (default: all)",
    )
    
    args = parser.parse_args()
    
    # Загружаем результаты
    results_file = os.path.join(args.results_dir, "final_results.json")
    if not os.path.exists(results_file):
        print(f"Results file not found: {results_file}")
        return
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Фильтруем промпты, если указаны
    if args.selected_prompts:
        results = [r for r in results if r.get('prompt_name') in args.selected_prompts]
    
    # Определяем выходную директорию
    output_dir = args.output_dir or os.path.join(args.results_dir, "trajectory_videos")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Processing {len(results)} prompts...")
    print(f"Output directory: {output_dir}\n")
    
    # Проверяем, есть ли вообще видео в директории
    all_videos = list(Path(args.results_dir).rglob("*.mp4"))
    if not all_videos:
        print("⚠️  WARNING: No video files found in results directory!")
        print(f"   This usually means tests didn't complete successfully.")
        print(f"   Please run the tests first:")
        print(f"   ./run_same_config_prompts.sh openvla/openvla-7b ./results_same_config_prompts 0 0")
        print("")
    else:
        print(f"✓ Found {len(all_videos)} video file(s) in results directory\n")
    
    # Обрабатываем каждый промпт
    processed_count = 0
    for result in results:
        prompt_name = result.get('prompt_name')
        feedback = result.get('feedback', '')
        
        print(f"Processing: {prompt_name}")
        
        # Находим видео
        videos = find_video_files(args.results_dir, prompt_name)
        if not videos:
            print(f"  ⚠️  No video found for {prompt_name}")
            print(f"     Searched in: {args.results_dir}")
            # Показываем, какие видео вообще есть
            all_videos = list(Path(args.results_dir).rglob("*.mp4"))
            if all_videos:
                print(f"     Found {len(all_videos)} video(s) total, but none match '{prompt_name}'")
            continue
        
        print(f"  ✓ Found {len(videos)} video(s)")
        
        # Загружаем действия
        actions, instruction_history, task_descriptions = load_actions_from_json(videos[0])
        
        if not actions:
            print(f"  No actions found for {prompt_name}")
            continue
        
        # Создаем видео с траекторией
        output_video = Path(output_dir) / f"{prompt_name}_trajectory.mp4"
        create_trajectory_overlay_video(
            videos[0],
            actions,
            output_video,
            prompt_name,
            feedback
        )
        processed_count += 1
    
    print(f"\n{'='*60}")
    if processed_count > 0:
        print(f"✓ Successfully processed {processed_count} prompt(s)")
        print(f"  Trajectory videos saved to: {output_dir}")
    else:
        print(f"⚠️  No videos were processed")
        print(f"  Make sure tests completed successfully and videos exist")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

