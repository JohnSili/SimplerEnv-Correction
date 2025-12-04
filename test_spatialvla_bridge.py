#!/usr/bin/env python3
"""Test SpatialVLA on bridge tasks with video saving"""

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.spatialvla.spatialvla_model import SpatialVLAInference
from simpler_env.utils.visualization import write_video
import numpy as np
import os
from pathlib import Path

def main():
    print("Starting test_spatialvla_bridge.py...", flush=True)
    # Create bridge environment - using carrot_on_plate as example
    # Available bridge tasks:
    # - 'widowx_carrot_on_plate'
    # - 'widowx_spoon_on_towel'
    # - 'widowx_stack_cube'
    # - 'widowx_put_eggplant_in_basket'
    print("Creating environment...", flush=True)
    env = simpler_env.make('widowx_carrot_on_plate')
    print("Environment created", flush=True)
    
    # Get the actual environment if wrapped - recursively unwrap
    actual_env = env
    while hasattr(actual_env, 'env'):
        actual_env = actual_env.env
    # Also try unwrapped attribute
    if hasattr(actual_env, 'unwrapped'):
        actual_env = actual_env.unwrapped
    
    # Initialize SpatialVLA with fine-tuned bridge model
    # action_ensemble_temp=-0.8 is used in bridge.sh for smoother actions
    print("Initializing SpatialVLA model...", flush=True)
    model = SpatialVLAInference(
        saved_model_path='IPEC-COMMUNITY/spatialvla-4b-224-sft-bridge',  # Use fine-tuned model
        unnorm_key='bridge_orig/1.0.0',  # Use bridge normalization
        policy_setup='widowx_bridge',
        action_scale=1.0,  # Standard scale
        action_ensemble_temp=-0.8,  # Use same temp as bridge.sh
    )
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
    
    # Save first image
    image = get_image_from_maniskill2_obs_dict(actual_env, obs)
    images.append(image.copy())
    
    while not (done or truncated):
        # IMPORTANT: Get current image BEFORE calling model.step
        # This ensures we use the latest observation
        image = get_image_from_maniskill2_obs_dict(actual_env, obs)
        
        # Get action from SpatialVLA using current image
        # Debug: check image history and model state
        if step_count < 3:
            print(f"Step {step_count}: Image history length: {len(model.image_history)}, "
                  f"obs_horizon: {model.obs_horizon}, obs_interval: {model.obs_interval}, "
                  f"num_obs_steps: {model.processor.num_obs_steps}, "
                  f"action_ensemble: {model.action_ensemble}, "
                  f"action_ensemble_temp: {model.action_ensemble_temp}")
            if model.action_ensemble and hasattr(model, 'action_ensembler'):
                print(f"  Action ensembler history length: {len(model.action_ensembler.action_history)}")
            # Debug: check if image is actually changing
            if step_count > 0 and len(model.image_history) >= 2:
                prev_image = model.image_history[-2]
                curr_image = model.image_history[-1] if len(model.image_history) > 0 else image
                image_diff = np.abs(curr_image.astype(float) - prev_image.astype(float)).mean()
                print(f"  Image difference from previous step: {image_diff:.4f}")
                print(f"  Current image stats: min={image.min()}, max={image.max()}, mean={image.mean():.2f}")
        
        # Store image hash to check if it's actually changing
        if step_count < 5:
            image_hash = hash(image.tobytes())
            print(f"  Image hash: {image_hash}")
            if step_count > 0:
                # Compare with previous image hash
                prev_hash = getattr(model, '_prev_image_hash', None)
                if prev_hash is not None:
                    print(f"  Image changed: {image_hash != prev_hash}")
            model._prev_image_hash = image_hash
        
        raw_action, action = model.step(image, instruction)
        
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
        # action dict has: 'world_vector', 'rot_axangle', 'gripper', 'terminate_episode'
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
        
        if step_count % 10 == 0:
            print(f"Step {step_count}: reward={reward}, done={done}, truncated={truncated}")
            if 'episode_stats' in info:
                stats = info['episode_stats']
                print(f"  Stats: success={stats.get('success', False)}, "
                      f"moved_correct_obj={stats.get('moved_correct_obj', False)}")
    
    episode_stats = info.get('episode_stats', {})
    success = episode_stats.get('success', False)
    
    print("\n=== Episode Complete ===")
    print(f"Total steps: {step_count}")
    print("Episode stats:", episode_stats)
    print(f"Success: {success}")
    
    # Save video
    output_dir = Path("results_spatialvla_bridge_test")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Create video filename based on success
    video_type = "success" if success else "failure"
    task_name = str(env.unwrapped.__class__.__name__) if hasattr(env, 'unwrapped') else "bridge_task"
    video_filename = f"{task_name}_episode_0_{video_type}.mp4"
    video_path = output_dir / video_filename
    
    print(f"\nSaving video to: {video_path}")
    write_video(str(video_path), images, fps=5)
    print(f"Video saved successfully!")

if __name__ == '__main__':
    main()
