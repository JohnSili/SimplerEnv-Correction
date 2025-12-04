from typing import Optional, Sequence, Dict, Any
import os
import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch
import cv2 as cv
from collections import deque


class OpenVLAInferenceWithChunking:
    """OpenVLA with action chunking support - can predict multiple actions ahead and correct mid-sequence."""
    
    def __init__(
        self,
        saved_model_path: str = "openvla/openvla-7b",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        horizon: int = 1,
        pred_action_horizon: int = 4,  # Predict 4 actions ahead
        exec_horizon: int = 1,  # Execute 1 action before checking for correction
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
        enable_correction: bool = True,  # Enable early stopping and replanning
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if policy_setup == "widowx_bridge":
            unnorm_key = "bridge_orig" if unnorm_key is None else unnorm_key
            self.sticky_gripper_num_repeat = 1
        elif policy_setup == "google_robot":
            unnorm_key = "fractal20220817_data" if unnorm_key is None else unnorm_key
            self.sticky_gripper_num_repeat = 15
        else:
            raise NotImplementedError(
                f"Policy setup {policy_setup} not supported for octo models. The other datasets can be found in the huggingface config.json file."
            )
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        print(f"*** Action chunking: pred_action_horizon={pred_action_horizon}, exec_horizon={exec_horizon} ***")
        print(f"*** Correction enabled: {enable_correction} ***")
        
        self.processor = AutoProcessor.from_pretrained(saved_model_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            saved_model_path,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).cuda()

        self.image_size = image_size
        self.action_scale = action_scale
        self.horizon = horizon
        self.pred_action_horizon = pred_action_horizon
        self.exec_horizon = exec_horizon
        self.enable_correction = enable_correction

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.task = None
        self.task_description = None
        self.num_image_history = 0
        self.enable_enhanced_prompts = True
        self.prompt_context_history = []
        self._last_prompt = None

        # Action plan for chunking
        self.action_plan = deque(maxlen=self.pred_action_horizon)
        self.plan_generation_step = None  # Track when plan was generated

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.num_image_history = 0
        self.prompt_context_history = []
        self._last_prompt = None
        self.action_plan.clear()
        self.plan_generation_step = None

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

    def predict_action_chunk(
        self, 
        inputs: dict, 
        num_actions: Optional[int] = None,
        unnorm_key: Optional[str] = None
    ) -> np.ndarray:
        """
        Predict a chunk of actions (multiple actions ahead).
        
        Args:
            inputs: Processor inputs
            num_actions: Number of actions to predict (default: self.pred_action_horizon)
            unnorm_key: Key for unnormalization
            
        Returns:
            Array of shape (num_actions, action_dim) with predicted actions
        """
        if num_actions is None:
            num_actions = self.pred_action_horizon
        if unnorm_key is None:
            unnorm_key = self.unnorm_key
            
        action_dim = self.vla.get_action_dim(unnorm_key)
        max_new_tokens = num_actions * action_dim
        
        # Generate tokens for multiple actions
        input_ids = inputs["input_ids"]
        
        # Add empty token if needed (same as in predict_action)
        if not torch.all(input_ids[:, -1] == 29871):
            input_ids = torch.cat(
                (input_ids, torch.unsqueeze(torch.Tensor([29871]).long(), dim=0).to(input_ids.device)), dim=1
            )
        
        with torch.no_grad():
            generated_ids = self.vla.generate(input_ids, max_new_tokens=max_new_tokens, do_sample=False)
            predicted_action_token_ids = generated_ids[0, -max_new_tokens:].cpu().numpy()
        
        # Decode action tokens to actions
        vocab_size = self.vla.vocab_size
        bin_centers = self.vla.bin_centers
        
        discretized_actions = vocab_size - predicted_action_token_ids
        discretized_actions = np.clip(discretized_actions - 1, a_min=0, a_max=bin_centers.shape[0] - 1)
        normalized_actions = bin_centers[discretized_actions]
        
        # Unnormalize actions
        action_norm_stats = self.vla.get_action_stats(unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high = np.array(action_norm_stats["q99"])
        action_low = np.array(action_norm_stats["q01"])
        
        # Reshape for processing per action
        normalized_actions_reshaped = normalized_actions.reshape(num_actions, action_dim)
        actions_reshaped = np.zeros_like(normalized_actions_reshaped)
        
        for i in range(num_actions):
            actions_reshaped[i] = np.where(
                mask,
                0.5 * (normalized_actions_reshaped[i] + 1) * (action_high - action_low) + action_low,
                normalized_actions_reshaped[i],
            )
        
        return actions_reshaped

    def should_replan(
        self, 
        info: Dict[str, Any], 
        step_count: int,
        context: Optional[Dict[str, Any]] = None
    ) -> tuple[bool, str]:
        """
        Decide if we should replan based on current state.
        This is called after executing exec_horizon actions.
        
        Returns:
            (should_replan: bool, reason: str)
        """
        if not self.enable_correction:
            return False, ""
        
        episode_stats = info.get('episode_stats', {}) if isinstance(info, dict) else {}
        
        # Check for critical failures that require immediate replanning
        if episode_stats.get('moved_wrong_obj', False):
            return True, "WRONG_OBJECT: Manipulating wrong object, need to replan"
        
        # Check if we're stuck (no progress for too long)
        if step_count > 20 and step_count % 5 == 0:  # Check every 5 steps after step 20
            if not episode_stats.get('is_src_obj_grasped', False):
                return True, "NO_GRASP_PROGRESS: No grasp achieved for too long, replan needed"
        
        # If object is grasped but not on target, continue with plan (don't replan yet)
        # This allows the predicted sequence to complete
        
        return False, ""

    def step(
        self, 
        image: np.ndarray, 
        task_description: Optional[str] = None, 
        *args, 
        **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description
            context: Optional[Dict[str, Any]], additional context for enhanced prompts
            info: Optional[Dict[str, Any]], current environment info for correction
            step_count: Optional[int], current step count for correction
            
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment
            correction_info: dict; information about correction/replanning
        """
        context = kwargs.get('context', {})
        info = kwargs.get('info', {})
        step_count = kwargs.get('step_count', 0)
        
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)
        image: Image.Image = Image.fromarray(image)
        
        # Enhance prompt with context if enabled
        if self.enable_enhanced_prompts and context:
            prompt = self._format_enhanced_prompt(task_description, context)
            if prompt != task_description:
                print(f"[enhanced-prompt] Step {step_count}: Original: {task_description}")
                print(f"[enhanced-prompt] Step {step_count}: Enhanced: {prompt}")
            if context.get('error_feedback') or context.get('manual_reset_count', 0) > 0:
                context_entry = {
                    'timestep': context.get('timestep', 0),
                    'context': context,
                    'original_prompt': task_description,
                    'enhanced_prompt': prompt
                }
                self.prompt_context_history.append(context_entry)
        else:
            prompt = task_description
        
        self._last_prompt = prompt
        
        correction_info = {
            'replanned': False,
            'reason': '',
            'actions_remaining_in_plan': len(self.action_plan),
        }
        
        # Check if we should replan (correction mechanism)
        if self.enable_correction and len(self.action_plan) > 0:
            should_replan, reason = self.should_replan(info, step_count, context)
            if should_replan:
                print(f"\n🔄 [CORRECTION] Step {step_count}: Replanning! Reason: {reason}")
                self.action_plan.clear()
                self.plan_generation_step = None
                correction_info['replanned'] = True
                correction_info['reason'] = reason
        
        # If action plan is empty, predict new chunk of actions
        if not self.action_plan:
            inputs = self.processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
            
            print(f"\n🎯 [CHUNKING] Step {step_count}: Predicting {self.pred_action_horizon} actions ahead...")
            action_chunk = self.predict_action_chunk(inputs, num_actions=self.pred_action_horizon)
            
            print(f"   ✅ Predicted {len(action_chunk)} actions:")
            for i, action in enumerate(action_chunk):
                print(f"      Action {i}: translation={action[:3]}, rotation={action[3:6]}, gripper={action[6]:.3f}")
            
            # Add ALL predicted actions to plan (will execute exec_horizon at a time)
            self.action_plan.extend(action_chunk)
            self.plan_generation_step = step_count
            
            correction_info['actions_remaining_in_plan'] = len(self.action_plan)
            correction_info['plan_generated_at_step'] = step_count
        
        # Get next action from plan
        raw_actions_current = self.action_plan.popleft()
        
        raw_action = {
            "world_vector": np.array(raw_actions_current[:3]),
            "rotation_delta": np.array(raw_actions_current[3:6]),
            "open_gripper": np.array(raw_actions_current[6:7]),
        }

        # Process raw_action to obtain the action to be sent to the maniskill2 environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_delta = np.asarray(
            raw_action["rotation_delta"], dtype=np.float64
        )
        roll, pitch, yaw = action_rotation_delta
        action_rotation_ax, action_rotation_angle = euler2axangle(roll, pitch, yaw)
        action_rotation_axangle = action_rotation_ax * action_rotation_angle
        action["rot_axangle"] = action_rotation_axangle * self.action_scale

        if self.policy_setup == "google_robot":
            current_gripper_action = raw_action["open_gripper"]
            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0])
            else:
                relative_gripper_action = self.previous_gripper_action - current_gripper_action
            self.previous_gripper_action = current_gripper_action

            if np.abs(relative_gripper_action) > 0.5 and (not self.sticky_action_is_on):
                self.sticky_action_is_on = True
                self.sticky_gripper_action = relative_gripper_action

            if self.sticky_action_is_on:
                self.gripper_action_repeat += 1
                relative_gripper_action = self.sticky_gripper_action

            if self.gripper_action_repeat == self.sticky_gripper_num_repeat:
                self.sticky_action_is_on = False
                self.gripper_action_repeat = 0
                self.sticky_gripper_action = 0.0

            action["gripper"] = relative_gripper_action

        elif self.policy_setup == "widowx_bridge":
            action["gripper"] = 2.0 * (raw_action["open_gripper"] > 0.5) - 1.0

        action["terminate_episode"] = np.array([0.0])
        return raw_action, action, correction_info

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    def _format_enhanced_prompt(
        self, base_task: str, context: Dict[str, Any]
    ) -> str:
        """Format an enhanced prompt with context information."""
        parts = [base_task]
        
        error_feedback = context.get('error_feedback')
        if error_feedback:
            parts.append(f"\n\nIMPORTANT FEEDBACK: {error_feedback}")
            parts.append("\nBased on this feedback, adjust your approach accordingly.")
        
        manual_reset_count = context.get('manual_reset_count', 0)
        if manual_reset_count > 0:
            parts.append(f"\nThis is attempt #{manual_reset_count + 1}. Previous attempts were not fully successful. Try a different strategy.")
        
        info = context.get('info', {})
        if isinstance(info, dict):
            if info.get('is_src_obj_grasped') is False and manual_reset_count == 0:
                parts.append("\n\nCURRENT STATUS: The object has NOT been grasped yet.")
                parts.append("ACTION NEEDED: Move closer to the object and ensure the gripper is properly positioned before closing.")
            elif info.get('moved_correct_obj') is True and info.get('src_on_target') is False:
                parts.append("\n\nCURRENT STATUS: You successfully grasped the object!")
                parts.append("ACTION NEEDED: Now carefully move the object to the target location and place it gently.")
            elif info.get('moved_wrong_obj') is True:
                parts.append("\n\nWARNING: You are manipulating the WRONG object!")
                parts.append("ACTION NEEDED: Release the current object and identify the correct target object.")
        
        timestep = context.get('timestep', 0)
        if timestep > 30:
            parts.append("\n\nPROGRESS UPDATE: You have been working on this task for a while.")
            parts.append("RECOMMENDATION: Be patient, slow down your movements, and focus on precision.")
        
        enhanced_prompt = " ".join(parts).strip()
        
        if len(enhanced_prompt) > 500:
            critical_parts = [base_task]
            if error_feedback:
                critical_parts.append(f"\n\nIMPORTANT FEEDBACK: {error_feedback}")
            enhanced_prompt = " ".join(critical_parts).strip()
        
        return enhanced_prompt

