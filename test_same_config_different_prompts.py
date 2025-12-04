#!/usr/bin/env python
"""
Скрипт для тестирования разных промптов-фидбеков на ОДНОЙ И ТОЙ ЖЕ конфигурации среды.

Это позволяет точно сравнить влияние разных промптов, так как все остальные параметры
(позиция робота, позиция объекта, начальное состояние) остаются идентичными.

Usage:
    python test_same_config_different_prompts.py \
        --ckpt-path openvla/openvla-7b \
        --logging-dir ./results_same_config_prompts \
        --gpu-id 0 \
        --obj-episode-id 0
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


# Разные варианты промптов-фидбеков для тестирования
PROMPT_VARIANTS = {
    "baseline_no_feedback": {
        "feedback": None,
        "description": "Базовый вариант без фидбека"
    },
    "spatial_left": {
        "feedback": "carrot is on the left side, move closer to the left side",
        "description": "Пространственный фидбек - левая сторона"
    },
    "spatial_right": {
        "feedback": "carrot is on the right side, move closer to the right side",
        "description": "Пространственный фидбек - правая сторона"
    },
    "distance": {
        "feedback": "move closer to the carrot before grasping",
        "description": "Фидбек о расстоянии"
    },
    "angle": {
        "feedback": "approach the carrot from above at a better angle",
        "description": "Фидбек об угле подхода"
    },
    "gripper": {
        "feedback": "open gripper wider and position it above the carrot",
        "description": "Фидбек о захвате"
    },
    "detailed_step_by_step": {
        "feedback": "the carrot is on the left side of the plate. Move your gripper to the left, position it directly above the carrot, then lower down and grasp it",
        "description": "Подробный пошаговый фидбек"
    },
    "minimal": {
        "feedback": "left side",
        "description": "Минималистичный фидбек"
    },
    "action_sequence": {
        "feedback": "first move left, then approach from above, then grasp",
        "description": "Фидбек как последовательность действий"
    },
    "correction_focused": {
        "feedback": "you are too far right, move left towards the carrot",
        "description": "Фидбек с фокусом на коррекцию"
    },
    "goal_oriented": {
        "feedback": "focus on reaching the carrot on the left side of the plate",
        "description": "Фидбек, ориентированный на цель"
    },
    "precision": {
        "feedback": "move slowly and precisely towards the carrot on the left",
        "description": "Фидбек о точности"
    },
}


def create_feedback_json(feedback: str | None, output_path: str):
    """Создает JSON файл с фидбеком."""
    if feedback is None:
        feedback_data = {"default": None}
    else:
        feedback_data = {"default": feedback}
    
    with open(output_path, 'w') as f:
        json.dump(feedback_data, f, indent=2)
    return output_path


def run_single_prompt_test(
    prompt_name: str,
    prompt_config: Dict[str, Any],
    base_args: Dict[str, Any],
    temp_dir: str,
) -> Dict[str, Any]:
    """Запускает один тест с заданным промптом."""
    print(f"\n{'='*80}")
    print(f"Testing prompt variant: {prompt_name}")
    print(f"Description: {prompt_config['description']}")
    print(f"Feedback: {prompt_config['feedback'] if prompt_config['feedback'] else 'None (baseline)'}")
    print(f"{'='*80}\n")
    
    # Создаем временный JSON файл с фидбеком
    feedback_json_path = os.path.join(temp_dir, f"feedback_{prompt_name}.json")
    create_feedback_json(prompt_config['feedback'], feedback_json_path)
    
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
        # ВАЖНО: Используем ОДИНАКОВЫЕ параметры для всех тестов
        "--robot-init-x", str(base_args["robot_init_x"]), str(base_args["robot_init_x"]), "1",
        "--robot-init-y", str(base_args["robot_init_y"]), str(base_args["robot_init_y"]), "1",
        # Используем конкретный episode ID для одинаковой конфигурации
        "--obj-variation-mode", "episode",
        "--obj-episode-range", str(base_args["obj_episode_id"]), str(base_args["obj_episode_id"] + 1),
        "--robot-init-rot-quat-center", "0", "0", "0", "1",
        "--robot-init-rot-rpy-range", "0", "0", "1", "0", "0", "1", "0", "0", "1",
        "--manual-reset-interval", str(base_args["manual_reset_interval"]),
        "--manual-reset-limit", str(base_args["manual_reset_limit"]),
    ]
    
    # Добавляем автоматический фидбек, если он задан
    if prompt_config['feedback'] is not None:
        cmd.extend(["--auto-feedback", feedback_json_path])
    
    # Добавляем тег для идентификации варианта промпта
    prompt_tag = f"prompt_{prompt_name}"
    if base_args.get("additional_env_save_tags"):
        cmd.extend(["--additional-env-save-tags", f"{base_args['additional_env_save_tags']}_{prompt_tag}"])
    else:
        cmd.extend(["--additional-env-save-tags", prompt_tag])
    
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
            timeout=base_args.get("timeout", 1800),  # 30 минут по умолчанию
        )
        
        # Парсим результаты из вывода
        success_rate = parse_success_rate(result.stdout)
        
        return {
            "prompt_name": prompt_name,
            "prompt_description": prompt_config['description'],
            "feedback": prompt_config['feedback'],
            "success_rate": success_rate,
            "returncode": result.returncode,
            "stdout": result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout,
            "stderr": result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr,
        }
    except subprocess.TimeoutExpired:
        return {
            "prompt_name": prompt_name,
            "prompt_description": prompt_config['description'],
            "feedback": prompt_config['feedback'],
            "success_rate": None,
            "returncode": -1,
            "error": "Timeout",
        }
    except Exception as e:
        return {
            "prompt_name": prompt_name,
            "prompt_description": prompt_config['description'],
            "feedback": prompt_config['feedback'],
            "success_rate": None,
            "returncode": -1,
            "error": str(e),
        }


def parse_success_rate(stdout: str) -> float | None:
    """Парсит success rate из вывода скрипта."""
    lines = stdout.split('\n')
    for line in reversed(lines):
        if "success rate:" in line.lower():
            try:
                parts = line.split("success rate:")
                if len(parts) > 1:
                    rate_str = parts[1].strip().split()[0]
                    return float(rate_str)
            except (ValueError, IndexError):
                pass
    return None


def collect_metrics_from_results(logging_dir: str, prompt_name: str) -> Dict[str, Any]:
    """Собирает дополнительные метрики из сохраненных результатов."""
    results_dir = Path(logging_dir)
    prompt_dirs = list(results_dir.rglob(f"*prompt_{prompt_name}*"))
    
    metrics = {
        "num_episodes": 0,
        "success_count": 0,
        "failure_count": 0,
    }
    
    for prompt_dir in prompt_dirs:
        video_files = list(prompt_dir.glob("*.mp4"))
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
    parser = argparse.ArgumentParser(description="Test different prompts on the same environment configuration")
    parser.add_argument(
        "--ckpt-path",
        default="openvla/openvla-7b",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--logging-dir",
        default="./results_same_config_prompts",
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
        help="Robot initial X position (same for all tests)",
    )
    parser.add_argument(
        "--robot-init-y",
        type=float,
        default=0.028,
        help="Robot initial Y position (same for all tests)",
    )
    parser.add_argument(
        "--obj-episode-id",
        type=int,
        default=0,
        help="Object episode ID (same for all tests - ensures identical environment config)",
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
        "--prompt-variants",
        type=str,
        nargs="+",
        default=None,
        help="Specific prompt variants to test (default: all)",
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
        current_dir = Path.cwd()
        if (current_dir / "simpler_env").exists():
            workspace_dir = str(current_dir)
        elif (current_dir.parent / "simpler_env").exists():
            workspace_dir = str(current_dir.parent)
        else:
            workspace_dir = str(current_dir)
    
    print(f"Workspace directory: {workspace_dir}")
    print(f"\n{'='*80}")
    print("TESTING DIFFERENT PROMPTS ON THE SAME CONFIGURATION")
    print(f"{'='*80}")
    print(f"Environment: {args.env_name}")
    print(f"Scene: {args.scene_name}")
    print(f"Robot position: ({args.robot_init_x}, {args.robot_init_y})")
    print(f"Object episode ID: {args.obj_episode_id}")
    print(f"Number of prompt variants: {len(PROMPT_VARIANTS)}")
    print(f"{'='*80}\n")
    
    # Создаем директории для результатов
    os.makedirs(args.logging_dir, exist_ok=True)
    temp_dir = os.path.join(args.logging_dir, "temp_feedbacks")
    os.makedirs(temp_dir, exist_ok=True)
    
    # Определяем, какие варианты промптов тестировать
    if args.prompt_variants:
        variants_to_test = {k: PROMPT_VARIANTS[k] for k in args.prompt_variants if k in PROMPT_VARIANTS}
    else:
        variants_to_test = PROMPT_VARIANTS
    
    # Сохраняем конфигурацию теста
    test_config = {
        "env_name": args.env_name,
        "scene_name": args.scene_name,
        "robot_init_x": args.robot_init_x,
        "robot_init_y": args.robot_init_y,
        "obj_episode_id": args.obj_episode_id,
        "prompt_variants_tested": list(variants_to_test.keys()),
    }
    config_file = os.path.join(args.logging_dir, "test_config.json")
    with open(config_file, 'w') as f:
        json.dump(test_config, f, indent=2)
    print(f"Test configuration saved to: {config_file}\n")
    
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
        "obj_episode_id": args.obj_episode_id,
        "manual_reset_interval": args.manual_reset_interval,
        "manual_reset_limit": args.manual_reset_limit,
        "workspace_dir": workspace_dir,
    }
    
    # Запускаем тесты для каждого варианта промпта
    results = []
    for i, (prompt_name, prompt_config) in enumerate(variants_to_test.items(), 1):
        print(f"\n[{i}/{len(variants_to_test)}] Testing: {prompt_name}")
        result = run_single_prompt_test(prompt_name, prompt_config, base_args, temp_dir)
        
        # Собираем дополнительные метрики
        metrics = collect_metrics_from_results(args.logging_dir, prompt_name)
        result.update(metrics)
        
        results.append(result)
        
        # Сохраняем промежуточные результаты
        results_file = os.path.join(args.logging_dir, "results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Completed: {prompt_name}")
        if result.get("success_rate") is not None:
            print(f"  Success rate: {result['success_rate']:.3f}")
    
    # Выводим итоговую таблицу результатов
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Prompt Variant':<30} {'Description':<40} {'Success Rate':<15} {'Status':<15}")
    print("-"*80)
    
    for result in results:
        prompt_name = result["prompt_name"]
        description = result.get("prompt_description", "")[:38] + ".." if len(result.get("prompt_description", "")) > 40 else result.get("prompt_description", "")
        success_rate = result.get("success_rate")
        status = "OK" if result.get("returncode") == 0 else "ERROR"
        
        if success_rate is not None:
            success_str = f"{success_rate:.3f}"
        else:
            success_str = "N/A"
        
        print(f"{prompt_name:<30} {description:<40} {success_str:<15} {status:<15}")
    
    # Сохраняем финальные результаты
    results_file = os.path.join(args.logging_dir, "final_results.json")
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to: {results_file}")
    print("="*80)
    
    # Выводим рекомендации
    if results:
        valid_results = [r for r in results if r.get("success_rate") is not None]
        if valid_results:
            best = max(valid_results, key=lambda x: x.get("success_rate", 0))
            baseline = next((r for r in valid_results if r["prompt_name"] == "baseline_no_feedback"), None)
            
            print("\n" + "="*80)
            print("ANALYSIS")
            print("="*80)
            if baseline:
                print(f"Baseline (no feedback): {baseline.get('success_rate', 0):.3f}")
            print(f"Best prompt: {best['prompt_name']} ({best.get('success_rate', 0):.3f})")
            if baseline and best['prompt_name'] != 'baseline_no_feedback':
                improvement = best.get('success_rate', 0) - baseline.get('success_rate', 0)
                print(f"Improvement: {improvement:+.3f} ({improvement/baseline.get('success_rate', 1)*100:+.1f}%)")
            print("="*80)


if __name__ == "__main__":
    main()

