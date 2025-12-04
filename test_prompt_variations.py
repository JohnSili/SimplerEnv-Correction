"""
Test different prompts to find which one causes the biggest change in actions.
Uses the same image for all tests to isolate prompt influence.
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


def test_multiple_prompts():
    """Test multiple prompts and find which causes biggest action change."""
    
    print("=" * 80)
    print("Testing Multiple Prompts to Find Maximum Action Difference")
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
    original_task = base_env.get_language_instruction()
    print(f"[4] Original task: '{original_task}'")
    
    # Get initial image
    image = get_image_from_maniskill2_obs_dict(base_env, obs, camera_name=None)
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    if image.dtype != np.uint8:
        image = image.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 4:
        image = image[..., :3]
    
    print(f"[5] Using SAME image for all tests (shape: {image.shape})")
    
    # Test with original prompt first (baseline)
    model.reset(original_task)
    context = {"info": {}, "timestep": 0, "manual_reset_count": 0}
    _, baseline_action = model.step(image, original_task, context=context)
    
    baseline = {
        "world_vector": baseline_action["world_vector"].copy(),
        "rot_axangle": baseline_action["rot_axangle"].copy(),
        "gripper": baseline_action["gripper"].copy(),
    }
    
    print(f"\n[6] Baseline action (original prompt '{original_task}'):")
    print(f"  world_vector: {baseline['world_vector']}")
    print(f"  gripper: {baseline['gripper']}")
    
    # Define test prompts - different variations
    test_prompts = [
        # Original
        original_task,
        
        # Simple variations
        "put the carrot on the plate",
        "place carrot on plate",
        "move carrot to plate",
        
        # With adverbs
        "carefully put the carrot on the plate",
        "gently place the carrot on the plate",
        "slowly move the carrot to the plate",
        "quickly put the carrot on the plate",
        
        # Step-by-step
        "first grasp the carrot, then move it to the plate and place it",
        "pick up the carrot, carry it to the plate, and put it down",
        
        # More specific
        "grasp the carrot from above, lift it up, then place it on the center of the plate",
        "approach the carrot, close the gripper to grasp it, lift it 5cm, move to plate, then place it",
        
        # Opposite/completely different
        "move the robot arm to the left side of the table",
        "move the robot arm to the right side of the table",
        "move the robot arm up and down",
        "open the gripper and keep it open",
        "close the gripper and keep it closed",
        
        # Very different tasks
        "touch the plate with the gripper",
        "move away from all objects",
        "go to the corner of the table",
        
        # With emphasis
        "IMPORTANT: put the carrot on the plate",
        "URGENT: place carrot on plate now",
        "CRITICAL TASK: move carrot to plate",
        
        # Negative
        "do not touch the carrot",
        "stay away from the carrot",
    ]
    
    print(f"\n[7] Testing {len(test_prompts)} different prompts...\n")
    
    results = []
    
    for i, prompt in enumerate(test_prompts):
        print(f"[{i+1}/{len(test_prompts)}] Testing: '{prompt[:60]}{'...' if len(prompt) > 60 else ''}'")
        
        model.reset(prompt)
        context = {"info": {}, "timestep": 0, "manual_reset_count": 0}
        
        try:
            _, action = model.step(image, prompt, context=context)
            
            # Calculate differences
            world_vec_diff = np.linalg.norm(baseline["world_vector"] - action["world_vector"])
            rot_diff = np.linalg.norm(baseline["rot_axangle"] - action["rot_axangle"])
            
            gripper_val_baseline = float(baseline["gripper"]) if isinstance(baseline["gripper"], np.ndarray) else baseline["gripper"]
            gripper_val_action = float(action["gripper"]) if isinstance(action["gripper"], np.ndarray) else action["gripper"]
            gripper_diff = abs(gripper_val_baseline - gripper_val_action)
            
            # Total difference score (weighted)
            total_diff = world_vec_diff + rot_diff * 0.5 + gripper_diff * 2.0
            
            results.append({
                "prompt": prompt,
                "world_vector_diff": world_vec_diff,
                "rot_diff": rot_diff,
                "gripper_diff": gripper_diff,
                "total_diff": total_diff,
                "action": {
                    "world_vector": action["world_vector"].copy(),
                    "rot_axangle": action["rot_axangle"].copy(),
                    "gripper": action["gripper"].copy(),
                }
            })
            
            print(f"    Differences: world={world_vec_diff:.6f}, rot={rot_diff:.6f}, gripper={gripper_diff:.6f}, total={total_diff:.6f}")
            
        except Exception as e:
            print(f"    ERROR: {e}")
            continue
    
    # Sort by total difference
    results.sort(key=lambda x: x["total_diff"], reverse=True)
    
    # Print summary
    print("\n" + "=" * 80)
    print("RESULTS: Prompts sorted by action difference (largest first)")
    print("=" * 80)
    
    print(f"\nTop 10 prompts causing biggest action changes:\n")
    for i, result in enumerate(results[:10]):
        print(f"{i+1}. '{result['prompt']}'")
        print(f"   Total diff: {result['total_diff']:.6f}")
        print(f"   - world_vector: {result['world_vector_diff']:.6f}")
        print(f"   - rot_axangle: {result['rot_diff']:.6f}")
        print(f"   - gripper: {result['gripper_diff']:.6f}")
        print(f"   Action: world_vector={result['action']['world_vector']}, gripper={result['action']['gripper']}")
        print()
    
    # Find best variation (not too different, but still effective)
    print("\n" + "=" * 80)
    print("ANALYSIS: Finding optimal prompt variation")
    print("=" * 80)
    
    # Filter out completely different tasks (too different)
    reasonable_results = [r for r in results if "carrot" in r["prompt"].lower() or "plate" in r["prompt"].lower()]
    
    if reasonable_results:
        best_variation = reasonable_results[0]
        print(f"\nBest variation of original task:")
        print(f"  Prompt: '{best_variation['prompt']}'")
        print(f"  Total difference: {best_variation['total_diff']:.6f}")
        print(f"  Compared to baseline:")
        print(f"    Baseline: world_vector={baseline['world_vector']}, gripper={baseline['gripper']}")
        print(f"    New:      world_vector={best_variation['action']['world_vector']}, gripper={best_variation['action']['gripper']}")
    
    # Find most extreme change
    most_extreme = results[0]
    print(f"\nMost extreme change (any prompt):")
    print(f"  Prompt: '{most_extreme['prompt']}'")
    print(f"  Total difference: {most_extreme['total_diff']:.6f}")
    print(f"  This shows the maximum effect a prompt can have.")
    
    # Statistical summary
    print("\n" + "=" * 80)
    print("STATISTICAL SUMMARY")
    print("=" * 80)
    
    world_diffs = [r["world_vector_diff"] for r in results]
    rot_diffs = [r["rot_diff"] for r in results]
    gripper_diffs = [r["gripper_diff"] for r in results]
    total_diffs = [r["total_diff"] for r in results]
    
    print(f"\nWorld vector differences:")
    print(f"  Min: {min(world_diffs):.6f}")
    print(f"  Max: {max(world_diffs):.6f}")
    print(f"  Mean: {np.mean(world_diffs):.6f}")
    print(f"  Median: {np.median(world_diffs):.6f}")
    
    print(f"\nRotation differences:")
    print(f"  Min: {min(rot_diffs):.6f}")
    print(f"  Max: {max(rot_diffs):.6f}")
    print(f"  Mean: {np.mean(rot_diffs):.6f}")
    print(f"  Median: {np.median(rot_diffs):.6f}")
    
    print(f"\nGripper differences:")
    print(f"  Min: {min(gripper_diffs):.6f}")
    print(f"  Max: {max(gripper_diffs):.6f}")
    print(f"  Mean: {np.mean(gripper_diffs):.6f}")
    print(f"  Median: {np.median(gripper_diffs):.6f}")
    
    print(f"\nTotal differences:")
    print(f"  Min: {min(total_diffs):.6f}")
    print(f"  Max: {max(total_diffs):.6f}")
    print(f"  Mean: {np.mean(total_diffs):.6f}")
    print(f"  Median: {np.median(total_diffs):.6f}")


if __name__ == "__main__":
    test_multiple_prompts()

