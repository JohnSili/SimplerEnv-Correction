#!/usr/bin/env python3
"""Test OpenVLA on bridge task with enhanced prompts and corrections"""

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.openvla.openvla_model import OpenVLAInference
from simpler_env.utils.visualization import write_video
import numpy as np
import os
from pathlib import Path

def main():
    print("Starting test_openvla_bridge_corrected.py...", flush=True)
    print("Using enhanced prompts with context for corrections", flush=True)
    
    # Create bridge environment
    print("Creating environment...", flush=True)
    env = simpler_env.make('widowx_carrot_on_plate')
    print("Environment created", flush=True)
    
    # Get the actual environment if wrapped
    actual_env = env
    while hasattr(actual_env, 'env'):
        actual_env = actual_env.env
    if hasattr(actual_env, 'unwrapped'):
        actual_env = actual_env.unwrapped
    
    # Initialize OpenVLA with enhanced prompts enabled
    print("Initializing OpenVLA model...", flush=True)
    model = OpenVLAInference(
        saved_model_path='openvla/openvla-7b',
        unnorm_key='bridge_orig',
        policy_setup='widowx_bridge',
        action_scale=1.0,
    )
    model.enable_enhanced_prompts = True  # Enable enhanced prompts
    print("Model initialized", flush=True)
    
    obs, reset_info = env.reset()
    instruction = actual_env.get_language_instruction()
    
    print("Reset info:", reset_info)
    print("Instruction:", instruction)
    
    # Reset model with instruction
    model.reset(instruction)
    
    # Store images for video
    images = []
    step_count = 0
    done, truncated = False, False
    manual_reset_count = 0
    error_feedback = None
    
    # Save first image
    image = get_image_from_maniskill2_obs_dict(actual_env, obs)
    images.append(image.copy())
    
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
        
        # Get action from OpenVLA with enhanced prompts
        raw_action, action = model.step(image, instruction, context=context)
        
        # Debug: print actions for first few steps
        if step_count < 5:
            print(f"\nStep {step_count} Actions:")
            print(f"  raw_action: world_vector={raw_action['world_vector']}, "
                  f"rotation_delta={raw_action['rotation_delta']}, "
                  f"open_gripper={raw_action['open_gripper']}")
            print(f"  action: world_vector={action['world_vector']}, "
                  f"rot_axangle={action['rot_axangle']}, "
                  f"gripper={action['gripper']}")
        
        # Convert action to env format
        env_action = np.concatenate([
            action['world_vector'],
            action['rot_axangle'],
            action['gripper']
        ])
        
        if step_count < 5:
            print(f"  env_action: {env_action}")
        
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
            print(f"\nStep {step_count}: New Instruction: {instruction}")
            model.reset(instruction)
        
        # Manual reset with feedback if needed (example: after 30 steps without success)
        if step_count >= 30 and step_count % 30 == 0:
            episode_stats = info.get('episode_stats', {})
            if not episode_stats.get('success', False):
                print(f"\n🔄 Manual reset at step {step_count}")
                print("Episode stats:", episode_stats)
                
                # Generate feedback based on stats
                if not episode_stats.get('is_src_obj_grasped', False):
                    error_feedback = "The object has not been grasped yet. Move closer and ensure proper gripper positioning."
                elif not episode_stats.get('src_on_target', False):
                    error_feedback = "Object is grasped but not on target. Carefully move to target location."
                else:
                    error_feedback = "Need to improve approach. Slow down and be more precise."
                
                print(f"Generated feedback: {error_feedback}")
                
                # Reset environment
                obs, reset_info = env.reset()
                instruction = actual_env.get_language_instruction()
                model.reset(instruction)
                manual_reset_count += 1
                step_count = 0
                images = [get_image_from_maniskill2_obs_dict(actual_env, obs).copy()]
                
                # Reset error_feedback after using it once
                error_feedback = None
        
        if step_count % 10 == 0:
            print(f"Step {step_count}: reward={reward}, done={done}, truncated={truncated}")
            if 'episode_stats' in info:
                stats = info['episode_stats']
                print(f"  Stats: success={stats.get('success', False)}, "
                      f"moved_correct_obj={stats.get('moved_correct_obj', False)}, "
                      f"is_src_obj_grasped={stats.get('is_src_obj_grasped', False)}")
    
    episode_stats = info.get('episode_stats', {})
    success = episode_stats.get('success', False)
    
    print("\n=== Episode Complete ===")
    print(f"Total steps: {step_count}")
    print(f"Manual resets: {manual_reset_count}")
    print("Episode stats:", episode_stats)
    print(f"Success: {success}")
    
    # Save video
    output_dir = Path("results_openvla_bridge_corrected")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    video_type = "success" if success else "failure"
    task_name = str(env.unwrapped.__class__.__name__) if hasattr(env, 'unwrapped') else "bridge_task"
    video_filename = f"{task_name}_episode_0_{video_type}.mp4"
    video_path = output_dir / video_filename
    
    print(f"\nSaving video to: {video_path}")
    write_video(str(video_path), images, fps=5)
    print(f"Video saved successfully!")
    print(f"✅ Done! Video saved to: {video_path}")

if __name__ == '__main__':
    main()

