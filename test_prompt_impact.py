"""
Test script to verify if prompt changes affect model predictions.
This will run a few steps with one instruction, then change it dramatically
and see if actions change.
"""

import os
import numpy as np
import torch
from PIL import Image

# Setup
os.environ["DISPLAY"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from simpler_env.policies.openvla.openvla_model import OpenVLAInference
from simpler_env.utils.env.env_builder import build_maniskill2_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict


def test_prompt_impact():
    """Test if changing prompt affects action predictions."""
    
    print("=" * 80)
    print("Testing Prompt Impact on OpenVLA Predictions")
    print("=" * 80)
    
    # Initialize model
    print("\n[1] Loading OpenVLA model...")
    model = OpenVLAInference(
        saved_model_path="openvla/openvla-7b",
        policy_setup="widowx_bridge",
        action_scale=1.0,
    )
    
    # Create environment
    print("[2] Creating environment...")
    env = build_maniskill2_env(
        "PutCarrotOnPlateInScene-v0",
        obs_mode="rgbd",
        robot="widowx",
        sim_freq=513,
        control_mode="arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
        control_freq=5,
        max_episode_steps=120,
        scene_name="bridge_table_1_v1",
        camera_cfgs={"add_segmentation": True},
    )
    
    # Reset environment
    print("[3] Resetting environment...")
    obs, _ = env.reset(options={
        "robot_init_options": {
            "init_xy": np.array([0.147, 0.028]),
            "init_rot_quat": np.array([0, 0, 0, 1]),
        },
        "obj_init_options": {"episode_id": 0},
    })
    
    base_env = env.unwrapped
    task_description = base_env.get_language_instruction()
    print(f"[4] Initial task description: '{task_description}'")
    
    # Get initial image
    image = get_image_from_maniskill2_obs_dict(base_env, obs, camera_name=None)
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]
    
    model.reset(task_description)
    
    # Test 1: Run a few steps with original instruction
    print("\n" + "=" * 80)
    print("TEST 1: Running 3 steps with ORIGINAL instruction")
    print("=" * 80)
    
    original_actions = []
    print(f"\nUsing SAME image for all tests to isolate prompt influence.")
    print(f"Image shape: {image.shape}, dtype: {image.dtype}")
    
    for step in range(3):
        context = {"info": {}, "timestep": step, "manual_reset_count": 0}
        raw_action, action = model.step(image, task_description, context=context)
        original_actions.append({
            "step": step,
            "world_vector": action["world_vector"].copy(),
            "rot_axangle": action["rot_axangle"].copy(),
            "gripper": action["gripper"].copy(),
        })
        print(f"Step {step}: world_vector={action['world_vector']}, gripper={action['gripper']}")
    
    print("\nNOTE: Actions are identical across steps because:")
    print("  - Same image input (deterministic)")
    print("  - Same prompt")
    print("  - Model uses do_sample=False (deterministic predictions)")
    
    # Test 2: Change instruction dramatically
    print("\n" + "=" * 80)
    print("TEST 2: Running 3 steps with CHANGED instruction")
    print("=" * 80)
    
    # Use completely different instruction
    changed_instruction = "move the robot arm to the left side of the table and open the gripper"
    print(f"Changed instruction: '{changed_instruction}'")
    
    model.reset(changed_instruction)
    
    changed_actions = []
    for step in range(3):
        context = {"info": {}, "timestep": step, "manual_reset_count": 0}
        raw_action, action = model.step(image, changed_instruction, context=context)
        changed_actions.append({
            "step": step,
            "world_vector": action["world_vector"].copy(),
            "rot_axangle": action["rot_axangle"].copy(),
            "gripper": action["gripper"].copy(),
        })
        print(f"Step {step}: world_vector={action['world_vector']}, gripper={action['gripper']}")
    
    # Test 3: Compare actions
    print("\n" + "=" * 80)
    print("TEST 3: Comparing actions")
    print("=" * 80)
    
    differences = []
    for i in range(min(len(original_actions), len(changed_actions))):
        orig = original_actions[i]
        changed = changed_actions[i]
        
        world_vec_diff = np.linalg.norm(orig["world_vector"] - changed["world_vector"])
        rot_diff = np.linalg.norm(orig["rot_axangle"] - changed["rot_axangle"])
        gripper_val_orig = float(orig["gripper"]) if isinstance(orig["gripper"], np.ndarray) else orig["gripper"]
        gripper_val_changed = float(changed["gripper"]) if isinstance(changed["gripper"], np.ndarray) else changed["gripper"]
        gripper_diff = abs(gripper_val_orig - gripper_val_changed)
        
        differences.append({
            "step": i,
            "world_vector_diff": world_vec_diff,
            "rot_diff": rot_diff,
            "gripper_diff": gripper_diff,
        })
        
        print(f"\nStep {i} differences (same image, different prompts):")
        print(f"  world_vector L2 norm: {world_vec_diff:.6f}")
        print(f"    Original: {orig['world_vector']}")
        print(f"    Changed:  {changed['world_vector']}")
        print(f"  rot_axangle L2 norm: {rot_diff:.6f}")
        print(f"  gripper difference: {gripper_diff:.6f}")
        
        # Calculate relative change percentage
        if np.linalg.norm(orig["world_vector"]) > 1e-6:
            world_rel_change = (world_vec_diff / np.linalg.norm(orig["world_vector"])) * 100
            print(f"  world_vector relative change: {world_rel_change:.2f}%")
    
    # Test 4: Test with enhanced prompt (current vs without enhancement)
    print("\n" + "=" * 80)
    print("TEST 4: Testing enhanced prompts vs plain instruction")
    print("=" * 80)
    
    # Disable enhanced prompts temporarily
    model.enable_enhanced_prompts = False
    model.reset(task_description)
    
    plain_actions = []
    for step in range(3):
        raw_action, action = model.step(image, task_description)
        plain_actions.append({
            "step": step,
            "world_vector": action["world_vector"].copy(),
            "gripper": action["gripper"].copy(),
        })
    
    # Enable enhanced prompts again
    model.enable_enhanced_prompts = True
    model.reset(task_description)
    
    enhanced_actions = []
    for step in range(3):
        context = {
            "info": {"is_src_obj_grasped": False, "moved_correct_obj": False},
            "timestep": step,
            "manual_reset_count": 0,
        }
        raw_action, action = model.step(image, task_description, context=context)
        enhanced_actions.append({
            "step": step,
            "world_vector": action["world_vector"].copy(),
            "gripper": action["gripper"].copy(),
        })
    
    # Compare plain vs enhanced
    print("\nComparing plain vs enhanced prompts:")
    for i in range(min(len(plain_actions), len(enhanced_actions))):
        plain = plain_actions[i]
        enhanced = enhanced_actions[i]
        
        world_vec_diff = np.linalg.norm(plain["world_vector"] - enhanced["world_vector"])
        gripper_val_plain = float(plain["gripper"]) if isinstance(plain["gripper"], np.ndarray) else plain["gripper"]
        gripper_val_enhanced = float(enhanced["gripper"]) if isinstance(enhanced["gripper"], np.ndarray) else enhanced["gripper"]
        gripper_diff = abs(gripper_val_plain - gripper_val_enhanced)
        
        print(f"\nStep {i}:")
        print(f"  world_vector diff: {world_vec_diff:.6f}")
        print(f"  gripper diff: {gripper_diff:.6f}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    # Calculate average differences
    avg_world_diff = np.mean([d["world_vector_diff"] for d in differences])
    avg_rot_diff = np.mean([d["rot_diff"] for d in differences])
    avg_gripper_diff = np.mean([d["gripper_diff"] for d in differences])
    
    print(f"\nAverage differences (original vs changed instruction):")
    print(f"  world_vector: {avg_world_diff:.6f}")
    print(f"  rot_axangle: {avg_rot_diff:.6f}")
    print(f"  gripper: {avg_gripper_diff:.6f}")
    
    if avg_world_diff < 0.001 and avg_rot_diff < 0.001 and avg_gripper_diff < 0.001:
        print("\n⚠️  WARNING: Actions are nearly identical despite instruction change!")
        print("   This suggests the model may not be responding to prompt changes.")
    elif avg_world_diff > 0.01 or avg_gripper_diff > 0.1:
        print("\n✓ Actions differ significantly - model IS responding to prompt changes.")
    else:
        print("\n? Actions differ moderately - may need more testing.")


if __name__ == "__main__":
    test_prompt_impact()

