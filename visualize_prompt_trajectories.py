#!/usr/bin/env python
"""
Скрипт для визуализации траекторий действий VLA для разных промптов.

Создает визуализацию, показывающую, как разные промпты влияют на стратегию VLA:
1. Графики траекторий действий (world_vector, rotation, gripper)
2. Side-by-side сравнение видео
3. Визуализация траекторий на изображениях

Usage:
    python visualize_prompt_trajectories.py \
        --results-dir ./results_same_config_prompts \
        --output-dir ./trajectory_visualizations
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import cv2
from PIL import Image, ImageDraw, ImageFont


def load_results(results_dir: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Загружает результаты и конфигурацию теста."""
    results_file = os.path.join(results_dir, "final_results.json")
    config_file = os.path.join(results_dir, "test_config.json")
    
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    config = {}
    if os.path.exists(config_file):
        with open(config_file, 'r') as f:
            config = json.load(f)
    
    return results, config


def find_video_files(results_dir: str, prompt_name: str) -> List[Path]:
    """Находит видео файлы для заданного промпта."""
    results_path = Path(results_dir)
    video_files = list(results_path.rglob(f"*prompt_{prompt_name}*.mp4"))
    return video_files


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


def create_trajectory_comparison_plot(
    results: List[Dict[str, Any]],
    output_path: str,
    config: Dict[str, Any],
    results_dir: str
):
    """Создает график сравнения траекторий для разных промптов."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Trajectory Comparison: Different Prompts Impact on VLA Strategy', 
                 fontsize=16, fontweight='bold')
    
    # Подготавливаем данные
    prompt_names = []
    success_rates = []
    feedbacks = []
    
    for result in results:
        prompt_names.append(result.get('prompt_name', 'unknown'))
        success_rates.append(result.get('success_rate', 0) if result.get('success_rate') is not None else 0)
        feedbacks.append(result.get('feedback', 'None'))
    
    # График 1: Success rates
    ax1 = axes[0, 0]
    colors = ['red' if name == 'baseline_no_feedback' else 'green' if rate > 0 else 'blue' 
              for name, rate in zip(prompt_names, success_rates)]
    bars = ax1.barh(prompt_names, success_rates, color=colors, alpha=0.7)
    ax1.set_xlabel('Success Rate', fontsize=12)
    ax1.set_title('Success Rate by Prompt', fontsize=14, fontweight='bold')
    ax1.set_xlim(0, 1.1)
    ax1.grid(axis='x', alpha=0.3)
    
    # График 2: Feedback length vs success
    ax2 = axes[0, 1]
    feedback_lengths = [len(fb) if fb else 0 for fb in feedbacks]
    ax2.scatter(feedback_lengths, success_rates, alpha=0.6, s=100)
    ax2.set_xlabel('Feedback Length (characters)', fontsize=12)
    ax2.set_ylabel('Success Rate', fontsize=12)
    ax2.set_title('Feedback Length vs Success', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    
    # График 3: Prompt categories
    ax3 = axes[1, 0]
    categories = {
        'spatial': [i for i, name in enumerate(prompt_names) if 'spatial' in name],
        'action': [i for i, name in enumerate(prompt_names) if 'action' in name or 'sequence' in name],
        'detailed': [i for i, name in enumerate(prompt_names) if 'detailed' in name],
        'baseline': [i for i, name in enumerate(prompt_names) if 'baseline' in name],
        'other': [i for i, name in enumerate(prompt_names) 
                 if not any(x in name for x in ['spatial', 'action', 'detailed', 'baseline'])],
    }
    
    category_means = {}
    for cat, indices in categories.items():
        if indices:
            category_means[cat] = np.mean([success_rates[i] for i in indices])
    
    if category_means:
        ax3.bar(category_means.keys(), category_means.values(), alpha=0.7, color='steelblue')
        ax3.set_ylabel('Mean Success Rate', fontsize=12)
        ax3.set_title('Success Rate by Prompt Category', fontsize=14, fontweight='bold')
        ax3.set_ylim(0, 1.1)
        ax3.grid(axis='y', alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # График 4: Action trajectory comparison (если есть данные)
    ax4 = axes[1, 1]
    # Пытаемся загрузить реальные траектории действий
    trajectory_data = {}
    for result in results:
        prompt_name = result.get('prompt_name')
        videos = find_video_files(results_dir, prompt_name)
        if videos:
            actions, _, _ = load_actions_from_json(videos[0])
            if actions:
                # Извлекаем world_vector траектории
                world_vectors = []
                for action in actions:
                    if 'world_vector' in action:
                        wv = action['world_vector']
                        if isinstance(wv, list) and len(wv) >= 2:
                            world_vectors.append([wv[0], wv[1]])  # x, y
                if world_vectors:
                    trajectory_data[prompt_name] = np.array(world_vectors)
    
    if trajectory_data:
        # Показываем траектории для нескольких промптов
        colors_map = plt.cm.tab20(np.linspace(0, 1, len(trajectory_data)))
        for (prompt_name, traj), color in zip(trajectory_data.items(), colors_map):
            if len(traj) > 0:
                ax4.plot(traj[:, 0], traj[:, 1], label=prompt_name[:20], 
                        color=color, alpha=0.7, linewidth=2)
                ax4.scatter(traj[0, 0], traj[0, 1], color=color, s=100, marker='o', zorder=5)
                ax4.scatter(traj[-1, 0], traj[-1, 1], color=color, s=100, marker='s', zorder=5)
        ax4.set_xlabel('X displacement', fontsize=12)
        ax4.set_ylabel('Y displacement', fontsize=12)
        ax4.set_title('Action Trajectories (World Vector)', fontsize=14, fontweight='bold')
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax4.grid(alpha=0.3)
        ax4.axhline(y=0, color='black', linestyle='--', linewidth=0.5)
        ax4.axvline(x=0, color='black', linestyle='--', linewidth=0.5)
    else:
        # Fallback: показываем относительное улучшение
        baseline_idx = next((i for i, name in enumerate(prompt_names) if 'baseline' in name), None)
        if baseline_idx is not None:
            baseline_rate = success_rates[baseline_idx]
            improvements = [rate - baseline_rate for rate in success_rates]
            colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
            ax4.barh(prompt_names, improvements, color=colors_imp, alpha=0.7)
            ax4.axvline(x=0, color='black', linestyle='--', linewidth=1)
            ax4.set_xlabel('Improvement vs Baseline', fontsize=12)
            ax4.set_title('Relative Improvement', fontsize=14, fontweight='bold')
            ax4.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Trajectory comparison plot saved to: {output_path}")
    plt.close()


def create_side_by_side_video(
    video_paths: List[Tuple[str, Path]],
    output_path: str,
    max_frames: int = 300
):
    """Создает side-by-side видео для сравнения разных промптов."""
    if not video_paths:
        print("No video files found")
        return
    
    # Загружаем все видео
    videos = []
    max_height = 0
    max_width = 0
    
    for prompt_name, video_path in video_paths:
        if not video_path.exists():
            print(f"Video not found: {video_path}")
            continue
        
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            max_height = max(max_height, frame.shape[0])
            max_width = max(max_width, frame.shape[1])
        cap.release()
        
        if frames:
            videos.append((prompt_name, frames))
    
    if not videos:
        print("No valid videos found")
        return
    
    # Определяем размеры выходного видео
    num_videos = len(videos)
    cols = min(3, num_videos)  # Максимум 3 колонки
    rows = (num_videos + cols - 1) // cols
    
    output_width = max_width * cols
    output_height = max_height * rows
    
    # Создаем выходное видео
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 5.0, (output_width, output_height))
    
    # Находим максимальное количество кадров
    max_frames = min(max_frames, max(len(frames) for _, frames in videos))
    
    for frame_idx in range(max_frames):
        combined_frame = np.zeros((output_height, output_width, 3), dtype=np.uint8)
        
        for vid_idx, (prompt_name, frames) in enumerate(videos):
            row = vid_idx // cols
            col = vid_idx % cols
            
            y_start = row * max_height
            x_start = col * max_width
            
            if frame_idx < len(frames):
                frame = frames[frame_idx]
                # Изменяем размер кадра, если нужно
                if frame.shape[0] != max_height or frame.shape[1] != max_width:
                    frame = cv2.resize(frame, (max_width, max_height))
                
                combined_frame[y_start:y_start+max_height, x_start:x_start+max_width] = frame
                
                # Добавляем текст с названием промпта
                cv2.putText(combined_frame, prompt_name[:30], 
                           (x_start + 10, y_start + 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(combined_frame)
    
    out.release()
    print(f"Side-by-side video saved to: {output_path}")


def create_trajectory_overlay_on_image(
    image: np.ndarray,
    trajectory: List[Dict[str, Any]],
    prompt_name: str,
    feedback: str
) -> np.ndarray:
    """Создает визуализацию траектории на изображении."""
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image)
    
    # Рисуем траекторию (если есть данные)
    if trajectory:
        # Пример: рисуем путь движения
        points = []
        for i, action in enumerate(trajectory):
            if 'world_vector' in action:
                # Преобразуем в координаты изображения (упрощенно)
                x = int(action['world_vector'][0] * 100 + image.shape[1] / 2)
                y = int(action['world_vector'][1] * 100 + image.shape[0] / 2)
                points.append((x, y))
        
        if len(points) > 1:
            for i in range(len(points) - 1):
                draw.line([points[i], points[i+1]], fill=(255, 0, 0), width=3)
    
    # Добавляем текст с промптом
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    text = f"{prompt_name}\n{feedback[:50] if feedback else 'No feedback'}"
    draw.rectangle([10, 10, 400, 100], fill=(0, 0, 0, 180))
    draw.text((15, 15), text, fill=(255, 255, 255), font=font)
    
    return np.array(pil_image)


def main():
    parser = argparse.ArgumentParser(description="Visualize prompt trajectories")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing test results",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for visualizations (default: results_dir/visualizations)",
    )
    parser.add_argument(
        "--create-comparison-video",
        action="store_true",
        help="Create side-by-side comparison video",
    )
    parser.add_argument(
        "--selected-prompts",
        nargs="+",
        default=None,
        help="Specific prompts to visualize (default: all)",
    )
    
    args = parser.parse_args()
    
    # Загружаем результаты
    results, config = load_results(args.results_dir)
    
    # Определяем выходную директорию
    output_dir = args.output_dir or os.path.join(args.results_dir, "visualizations")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loaded {len(results)} prompt variants")
    print(f"Output directory: {output_dir}\n")
    
    # Фильтруем промпты, если указаны
    if args.selected_prompts:
        results = [r for r in results if r.get('prompt_name') in args.selected_prompts]
        print(f"Filtered to {len(results)} prompts: {args.selected_prompts}\n")
    
    # Создаем график сравнения
    comparison_plot = os.path.join(output_dir, "trajectory_comparison.png")
    create_trajectory_comparison_plot(results, comparison_plot, config, args.results_dir)
    
    # Создаем side-by-side видео, если запрошено
    if args.create_comparison_video:
        print("\nCreating side-by-side comparison video...")
        video_paths = []
        for result in results:
            prompt_name = result.get('prompt_name')
            videos = find_video_files(args.results_dir, prompt_name)
            if videos:
                # Берем первое найденное видео
                video_paths.append((prompt_name, videos[0]))
        
        if video_paths:
            comparison_video = os.path.join(output_dir, "prompt_comparison_side_by_side.mp4")
            create_side_by_side_video(video_paths, comparison_video)
        else:
            print("No video files found for comparison")
    
    # Сохраняем сводку
    summary = {
        "num_prompts": len(results),
        "prompts_tested": [r.get('prompt_name') for r in results],
        "config": config,
    }
    summary_file = os.path.join(output_dir, "visualization_summary.json")
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nVisualization complete!")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

