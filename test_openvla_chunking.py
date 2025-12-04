#!/usr/bin/env python3
"""Test OpenVLA with action chunking (4 actions ahead) and correction mechanism"""

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.openvla.openvla_model_chunking import OpenVLAInferenceWithChunking
from simpler_env.utils.visualization import write_video
import numpy as np
import os
from pathlib import Path

def main():
    print("=" * 80)
    print("🚀 Тест OpenVLA с Action Chunking и корректировкой")
    print("=" * 80)
    print("Конфигурация:")
    print("  - Предсказание: 4 действия вперед")
    print("  - Исполнение: 1 действие за раз (с проверкой на корректировку)")
    print("  - Корректировка: включена (репланнинг при ошибках)")
    print("=" * 80)
    
    # Create bridge environment
    print("\n📦 Создание окружения...", flush=True)
    env = simpler_env.make('widowx_carrot_on_plate')
    print("✅ Окружение создано", flush=True)
    
    # Get the actual environment if wrapped
    actual_env = env
    while hasattr(actual_env, 'env'):
        actual_env = actual_env.env
    if hasattr(actual_env, 'unwrapped'):
        actual_env = actual_env.unwrapped
    
    # Initialize OpenVLA with chunking support
    print("\n🤖 Инициализация OpenVLA с chunking...", flush=True)
    model = OpenVLAInferenceWithChunking(
        saved_model_path='openvla/openvla-7b',
        unnorm_key='bridge_orig',
        policy_setup='widowx_bridge',
        pred_action_horizon=2,  # Predict 4 actions ahead
        exec_horizon=1,  # Execute 1 action before checking for correction
        action_scale=0.8,
        enable_correction=True,  # Enable early stopping and replanning
    )
    model.enable_enhanced_prompts = True
    print("✅ Модель инициализирована", flush=True)
    
    obs, reset_info = env.reset()
    instruction = actual_env.get_language_instruction()
    
    print(f"\n📋 Инструкция: {instruction}")
    print(f"📊 Reset info: {reset_info.get('episode_id', 'N/A')}")
    
    # Reset model with instruction
    model.reset(instruction)
    
    # Store images for video
    images = []
    step_count = 0
    done, truncated = False, False
    manual_reset_count = 0
    error_feedback = None
    replan_count = 0
    
    # Save first image
    image = get_image_from_maniskill2_obs_dict(actual_env, obs)
    images.append(image.copy())
    
    print("\n" + "=" * 80)
    print("🎬 Начало выполнения задачи")
    print("=" * 80)
    
    while not (done or truncated):
        # Get current image
        image = get_image_from_maniskill2_obs_dict(actual_env, obs)
        
        # Prepare context for enhanced prompts
        context = {
            'timestep': step_count,
            'info': info.get('episode_stats', {}) if 'info' in locals() else {},
            'manual_reset_count': manual_reset_count,
            'error_feedback': error_feedback,
        }
        
        # Get action from OpenVLA with chunking and correction
        raw_action, action, correction_info = model.step(
            image, 
            instruction, 
            context=context,
            info=info if 'info' in locals() else {},
            step_count=step_count
        )
        
        # Track replanning
        if correction_info.get('replanned', False):
            replan_count += 1
            print(f"\n🔄 [REPLAN #{replan_count}] {correction_info.get('reason', 'Unknown reason')}")
        
        # Debug: print actions for first few steps
        if step_count < 10:
            print(f"\n📝 Step {step_count}:")
            print(f"   raw_action: world_vector={raw_action['world_vector']}, "
                  f"rotation_delta={raw_action['rotation_delta']}, "
                  f"open_gripper={raw_action['open_gripper']}")
            print(f"   action: world_vector={action['world_vector']}, "
                  f"rot_axangle={action['rot_axangle']}, "
                  f"gripper={action['gripper']}")
            print(f"   Actions in plan: {correction_info.get('actions_remaining_in_plan', 0)}")
            if correction_info.get('plan_generated_at_step') == step_count:
                print(f"   ✨ New plan generated!")
        
        # Convert action to env format
        env_action = np.concatenate([
            action['world_vector'],
            action['rot_axangle'],
            action['gripper']
        ])
        
        # Step environment
        obs, reward, done, truncated, info = env.step(env_action)
        
        # Get new image for next iteration (and for video)
        image = get_image_from_maniskill2_obs_dict(actual_env, obs)
        images.append(image.copy())
        
        step_count += 1
        
        # Check for new instruction (for long horizon tasks)
        new_instruction = actual_env.get_language_instruction()
        if new_instruction != instruction:
            instruction = new_instruction
            print(f"\n📋 Step {step_count}: Новая инструкция: {instruction}")
            model.reset(instruction)
        
        if step_count % 10 == 0:
            episode_stats = info.get('episode_stats', {})
            print(f"\n📊 Step {step_count}: reward={reward:.3f}, done={done}, truncated={truncated}")
            print(f"   Stats: success={episode_stats.get('success', False)}, "
                  f"moved_correct_obj={episode_stats.get('moved_correct_obj', False)}, "
                  f"is_src_obj_grasped={episode_stats.get('is_src_obj_grasped', False)}, "
                  f"src_on_target={episode_stats.get('src_on_target', False)}")
            print(f"   Replans: {replan_count}, Actions in plan: {len(model.action_plan)}")
    
    episode_stats = info.get('episode_stats', {})
    success = episode_stats.get('success', False)
    
    print("\n" + "=" * 80)
    print("🏁 Эпизод завершен")
    print("=" * 80)
    print(f"Всего шагов: {step_count}")
    print(f"Репланнингов: {replan_count}")
    print(f"Manual resets: {manual_reset_count}")
    print(f"Статистика эпизода: {episode_stats}")
    print(f"Успех: {'✅' if success else '❌'}")
    print("=" * 80)
    
    # Save video
    output_dir = Path("results_openvla_chunking")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    video_type = "success" if success else "failure"
    task_name = str(env.unwrapped.__class__.__name__) if hasattr(env, 'unwrapped') else "bridge_task"
    video_filename = f"{task_name}_chunking_replans_{replan_count}_{video_type}.mp4"
    video_path = output_dir / video_filename
    
    print(f"\n💾 Сохранение видео в: {video_path}")
    write_video(str(video_path), images, fps=5)
    print(f"✅ Видео сохранено!")
    print(f"📁 Путь: {video_path}")

if __name__ == '__main__':
    main()

