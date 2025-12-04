#!/usr/bin/env python3
"""Test SpatialVLA with fine-tuned bridge model on google_robot_pick_coke_can task"""

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.spatialvla.spatialvla_model import SpatialVLAInference
import numpy as np

def main():
    # Create environment
    env = simpler_env.make('google_robot_pick_coke_can')
    
    # Get the actual environment if wrapped - recursively unwrap
    actual_env = env
    while hasattr(actual_env, 'env'):
        actual_env = actual_env.env
    # Also try unwrapped attribute
    if hasattr(actual_env, 'unwrapped'):
        actual_env = actual_env.unwrapped
    
    # Initialize SpatialVLA with base model (fine-tuned version has compatibility issues)
    # For google_robot tasks, use google_robot policy_setup
    model = SpatialVLAInference(
        saved_model_path='IPEC-COMMUNITY/spatialvla-4b-224-pt',
        unnorm_key='fractal20220817_data/0.1.0',  # Use fractal normalization for Google Robot
        policy_setup='google_robot',
        action_scale=1.0,
    )
    
    obs, reset_info = env.reset()
    instruction = actual_env.get_language_instruction()
    
    print("Reset info:", reset_info)
    print("Instruction:", instruction)
    
    # Reset model with instruction
    model.reset(instruction)
    
    done, truncated = False, False
    step_count = 0
    
    while not (done or truncated):
        # Get image from observation
        image = get_image_from_maniskill2_obs_dict(actual_env, obs)
        
        # Get action from SpatialVLA
        raw_action, action = model.step(image, instruction)
        
        # Convert action to env format
        # action dict has: 'world_vector', 'rot_axangle', 'gripper', 'terminate_episode'
        env_action = np.concatenate([
            action['world_vector'],
            action['rot_axangle'],
            action['gripper']
        ])
        
        # Step environment
        obs, reward, done, truncated, info = env.step(env_action)
        
        step_count += 1
        
        # Check for new instruction (for long horizon tasks)
        new_instruction = actual_env.get_language_instruction()
        if new_instruction != instruction:
            instruction = new_instruction
            print(f"\nStep {step_count}: New Instruction: {instruction}")
            model.reset(instruction)
        
        if step_count % 10 == 0:
            print(f"Step {step_count}: reward={reward}, done={done}, truncated={truncated}")
    
    episode_stats = info.get('episode_stats', {})
    print("\n=== Episode Complete ===")
    print(f"Total steps: {step_count}")
    print("Episode stats:", episode_stats)
    print(f"Success: {episode_stats.get('success', False)}")

if __name__ == '__main__':
    main()
