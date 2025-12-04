#!/usr/bin/env python
"""
Pipeline для тестирования разных промптов-фидбеков.

Этот скрипт автоматически запускает эпизоды с разными вариантами фидбека
и собирает метрики для сравнения их влияния на поведение робота.

Usage:
    python test_feedback_pipeline.py \
        --ckpt-path openvla/openvla-7b \
        --logging-dir ./results_feedback_test \
        --gpu-id 0 \
        --num-episodes 5
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Any
import numpy as np


# Определяем разные варианты фидбеков для тестирования
FEEDBACK_VARIANTS = {
    "no_feedback": None,  # Без фидбека (базовая линия)
    "spatial_left": "carrot is on the left side, move closer to the left side",
    "spatial_right": "carrot is on the right side, move closer to the right side",
    "distance": "move closer to the carrot before grasping",
    "angle": "approach the carrot from above at a better angle",
    "gripper": "open gripper wider and position it above the carrot",
    "detailed": "the carrot is on the left side of the plate. Move your gripper to the left, position it directly above the carrot, then lower down and grasp it",
    "minimal": "left side",
    "action_oriented": "first move left, then approach from above, then grasp",
}


def create_feedback_json(feedback: str | None, output_path: str):
    """Создает JSON файл с фидбеком для использования в auto-feedback."""
    if feedback is None:
        feedback_data = {"default": None}
    else:
        feedback_data = {"default": feedback}
    
    with open(output_path, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    return output_path


def run_single_test(
    feedback_name: str,
    feedback_text: str | None,
    base_args: Dict[str, Any],
    temp_dir: str,
) -> Dict[str, Any]:
    """Запускает один тест с заданным фидбеком."""
    print(f"\n{'='*80}")
    print(f"Testing feedback variant: {feedback_name}")
    print(f"Feedback: {feedback_text if feedback_text else 'None (baseline)'}")
    print(f"{'='*80}\n")
    
    # Создаем временный JSON файл с фидбеком
    feedback_json_path = os.path.join(temp_dir, f"feedback_{feedback_name}.json")
    create_feedback_json(feedback_text, feedback_json_path)
    
    # Формируем команду
    cmd = [
        "python", "simpler_env/main_inference.py",
        "--policy-model", base_args["policy_model"],
        "--ckpt-path", base_args["ckpt_path"],
        "--action-ensemble-temp", str(base_args["action_ensemble_temp"]),
        "--logging-dir", base_args["logging_dir"],
        "--robot", base_args["robot"],
        "--policy-setup", base_args["policy_setup"],
        "--control-freq", str(base_args["control_freq"]),
        "--sim-freq", str(base_args["sim_freq"]),
        "--max-episode-steps", str(base_args["max_episode_steps"]),
        "--env-name", base_args["env_name"],
        "--scene-name", base_args["scene_name"],
        "--rgb-overlay-path", base_args["rgb_overlay_path"],
        "--robot-init-x", str(base_args["robot_init_x"]), str(base_args["robot_init_x"]), "1",
        "--robot-init-y", str(base_args["robot_init_y"]), str(base_args["robot_init_y"]), "1",
        "--obj-variation-mode", "episode",
        "--obj-episode-range", str(base_args["obj_episode_start"]), str(base_args["obj_episode_end"]),
        "--robot-init-rot-quat-center", "0", "0", "0", "1",
        "--robot-init-rot-rpy-range", "0", "0", "1", "0", "0", "1", "0", "0", "1",
        "--manual-reset-interval", str(base_args["manual_reset_interval"]),
        "--manual-reset-limit", str(base_args["manual_reset_limit"]),
    ]
    
    # Добавляем автоматический фидбек, если он задан
    if feedback_text is not None:
        cmd.extend(["--auto-feedback", feedback_json_path])
    
    # Добавляем тег для идентификации варианта
    feedback_tag = f"feedback_{feedback_name}"
    if base_args.get("additional_env_save_tags"):
        cmd.extend(["--additional-env-save-tags", f"{base_args['additional_env_save_tags']}_{feedback_tag}"])
    else:
        cmd.extend(["--additional-env-save-tags", feedback_tag])
    
    # Устанавливаем GPU
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(base_args["gpu_id"])
    env["DISPLAY"] = ""
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    
    # Запускаем тест
    try:
        result = subprocess.run(
            cmd,
            cwd=base_args["workspace_dir"],
            env=env,
            capture_output=True,
            text=True,
            timeout=base_args.get("timeout", 3600),  # 1 час по умолчанию
        )
        
        # Парсим результаты из вывода
        success_rate = parse_success_rate(result.stdout)
        
        return {
            "feedback_name": feedback_name,
            "feedback_text": feedback_text,
            "success_rate": success_rate,
            "returncode": result.returncode,
            "stdout": result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout,  # Последние 2000 символов
            "stderr": result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr,
        }
    except subprocess.TimeoutExpired:
        return {
            "feedback_name": feedback_name,
            "feedback_text": feedback_text,
            "success_rate": None,
            "returncode": -1,
            "error": "Timeout",
        }
    except Exception as e:
        return {
            "feedback_name": feedback_name,
            "feedback_text": feedback_text,
            "success_rate": None,
            "returncode": -1,
            "error": str(e),
        }


def parse_success_rate(stdout: str) -> float | None:
    """Парсит success rate из вывода скрипта."""
    # Ищем строки вида "Completed X episode(s); success rate: Y.YYY"
    lines = stdout.split('\n')
    for line in reversed(lines):  # Ищем с конца
        if "success rate:" in line.lower():
            try:
                parts = line.split("success rate:")
                if len(parts) > 1:
                    rate_str = parts[1].strip().split()[0]
                    return float(rate_str)
            except (ValueError, IndexError):
                pass
    return None


def collect_metrics_from_results(logging_dir: str, feedback_name: str) -> Dict[str, Any]:
    """Собирает дополнительные метрики из сохраненных результатов."""
    # Ищем директории с результатами для данного фидбека
    results_dir = Path(logging_dir)
    feedback_dirs = list(results_dir.rglob(f"*feedback_{feedback_name}*"))
    
    metrics = {
        "num_episodes": 0,
        "success_count": 0,
        "failure_count": 0,
        "avg_steps": [],
        "grasp_attempts": [],
    }
    
    for feedback_dir in feedback_dirs:
        # Ищем видео файлы (success/failure)
        video_files = list(feedback_dir.glob("*.mp4"))
        for video_file in video_files:
            metrics["num_episodes"] += 1
            if "success" in video_file.name.lower():
                metrics["success_count"] += 1
            elif "failure" in video_file.name.lower():
                metrics["failure_count"] += 1
    
    if metrics["num_episodes"] > 0:
        metrics["success_rate"] = metrics["success_count"] / metrics["num_episodes"]
    else:
        metrics["success_rate"] = None
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Test different feedback prompts")
    parser.add_argument(
        "--ckpt-path",
        default="openvla/openvla-7b",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--logging-dir",
        default="./results_feedback_test",
        help="Directory for test results",
    )
    parser.add_argument(
        "--gpu-id",
        default="0",
        help="GPU ID to use",
    )
    parser.add_argument(
        "--policy-model",
        default="openvla",
        help="Policy model type",
    )
    parser.add_argument(
        "--action-ensemble-temp",
        type=float,
        default=-0.8,
        help="Action ensemble temperature",
    )
    parser.add_argument(
        "--robot",
        default="widowx",
        help="Robot type",
    )
    parser.add_argument(
        "--policy-setup",
        default="widowx_bridge",
        help="Policy setup",
    )
    parser.add_argument(
        "--env-name",
        default="PutCarrotOnPlateInScene-v0",
        help="Environment name",
    )
    parser.add_argument(
        "--scene-name",
        default="bridge_table_1_v1",
        help="Scene name",
    )
    parser.add_argument(
        "--rgb-overlay-path",
        default="ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png",
        help="RGB overlay path",
    )
    parser.add_argument(
        "--robot-init-x",
        type=float,
        default=0.147,
        help="Robot initial X position",
    )
    parser.add_argument(
        "--robot-init-y",
        type=float,
        default=0.028,
        help="Robot initial Y position",
    )
    parser.add_argument(
        "--obj-episode-start",
        type=int,
        default=0,
        help="Object episode range start",
    )
    parser.add_argument(
        "--obj-episode-end",
        type=int,
        default=5,
        help="Object episode range end (number of episodes to test)",
    )
    parser.add_argument(
        "--manual-reset-interval",
        type=int,
        default=20,
        help="Manual reset interval",
    )
    parser.add_argument(
        "--manual-reset-limit",
        type=int,
        default=2,
        help="Manual reset limit",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=120,
        help="Maximum episode steps",
    )
    parser.add_argument(
        "--control-freq",
        type=int,
        default=5,
        help="Control frequency",
    )
    parser.add_argument(
        "--sim-freq",
        type=int,
        default=500,
        help="Simulation frequency",
    )
    parser.add_argument(
        "--feedback-variants",
        type=str,
        nargs="+",
        default=None,
        help="Specific feedback variants to test (default: all)",
    )
    parser.add_argument(
        "--workspace-dir",
        default=None,
        help="Workspace directory (default: current directory)",
    )
    
    args = parser.parse_args()
    
    # Определяем рабочую директорию
    if args.workspace_dir:
        workspace_dir = args.workspace_dir
    else:
        # Пытаемся найти workspace автоматически
        current_dir = Path.cwd()
        if (current_dir / "simpler_env").exists():
            workspace_dir = str(current_dir)
        elif (current_dir.parent / "simpler_env").exists():
            workspace_dir = str(current_dir.parent)
        else:
            workspace_dir = str(current_dir)
    
    print(f"Workspace directory: {workspace_dir}")
    
    # Создаем директории для результатов
    os.makedirs(args.logging_dir, exist_ok=True)
    temp_dir = os.path.join(args.logging_dir, "temp_feedbacks")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Определяем, какие варианты фидбека тестировать
    if args.feedback_variants:
        variants_to_test = {k: FEEDBACK_VARIANTS[k] for k in args.feedback_variants if k in FEEDBACK_VARIANTS}
    else:
        variants_to_test = FEEDBACK_VARIANTS
    
    # Подготавливаем базовые аргументы
    base_args = {
        "policy_model": args.policy_model,
        "ckpt_path": args.ckpt_path,
        "action_ensemble_temp": args.action_ensemble_temp,
        "logging_dir": args.logging_dir,
        "gpu_id": args.gpu_id,
        "robot": args.robot,
        "policy_setup": args.policy_setup,
        "control_freq": args.control_freq,
        "sim_freq": args.sim_freq,
        "max_episode_steps": args.max_episode_steps,
        "env_name": args.env_name,
        "scene_name": args.scene_name,
        "rgb_overlay_path": args.rgb_overlay_path,
        "robot_init_x": args.robot_init_x,
        "robot_init_y": args.robot_init_y,
        "obj_episode_start": args.obj_episode_start,
        "obj_episode_end": args.obj_episode_end,
        "manual_reset_interval": args.manual_reset_interval,
        "manual_reset_limit": args.manual_reset_limit,
        "workspace_dir": workspace_dir,
    }
    
    # Запускаем тесты для каждого варианта фидбека
    results = []
    for feedback_name, feedback_text in variants_to_test.items():
        result = run_single_test(feedback_name, feedback_text, base_args, temp_dir)
        
        # Собираем дополнительные метрики
        metrics = collect_metrics_from_results(args.logging_dir, feedback_name)
        result.update(metrics)
        
        results.append(result)
        
        # Сохраняем промежуточные результаты
        results_file = os.path.join(args.logging_dir, "results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Выводим итоговую таблицу результатов
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Feedback Variant':<30} {'Success Rate':<15} {'Episodes':<10} {'Status':<15}")
    print("-"*80)
    
    for result in results:
        feedback_name = result["feedback_name"]
        success_rate = result.get("success_rate")
        num_episodes = result.get("num_episodes", 0)
        status = "OK" if result.get("returncode") == 0 else "ERROR"
        
        if success_rate is not None:
            success_str = f"{success_rate:.3f}"
        else:
            success_str = "N/A"
        
        print(f"{feedback_name:<30} {success_str:<15} {num_episodes:<10} {status:<15}")
    
    # Сохраняем финальные результаты
    results_file = os.path.join(args.logging_dir, "final_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    print("="*80)


if __name__ == "__main__":
    main()

