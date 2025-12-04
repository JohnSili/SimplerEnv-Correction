from typing import Optional, Sequence, Dict, Any
import os
import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle
from transformers import AutoModelForVision2Seq, AutoProcessor
from PIL import Image
import torch
import cv2 as cv


class OpenVLAInference:
    def __init__(
        self,
        saved_model_path: str = "openvla/openvla-7b",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        horizon: int = 1,
        pred_action_horizon: int = 1,
        exec_horizon: int = 1,
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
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
        self.processor = AutoProcessor.from_pretrained(saved_model_path, trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            saved_model_path,
            attn_implementation="flash_attention_2",  # [Optional] Requires `flash_attn`
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).cuda()

        self.image_size = image_size
        self.action_scale = action_scale
        self.horizon = horizon
        self.pred_action_horizon = pred_action_horizon
        self.exec_horizon = exec_horizon

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.task = None
        self.task_description = None
        self.num_image_history = 0
        self.enable_enhanced_prompts = True  # Enable enhanced prompts by default
        self.prompt_context_history = []  # Store context for prompt enhancement
        self._last_prompt = None  # Track last prompt for debugging

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.num_image_history = 0
        self.prompt_context_history = []  # Reset context history
        self._last_prompt = None  # Reset prompt tracking

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
            context: Optional[Dict[str, Any]], additional context for enhanced prompts:
                - 'info': Dict with episode info (success metrics, states)
                - 'timestep': int, current timestep
                - 'previous_attempts': List[str], descriptions of previous attempts
                - 'error_feedback': Optional[str], feedback about what went wrong
                - 'manual_reset_count': int, number of manual resets
                - 'eef_pos': Optional[np.ndarray], end-effector position
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        # Extract context from kwargs
        context = kwargs.get('context', {})
        
        # Debug: check if context is being passed
        if not context and self.enable_enhanced_prompts:
            # Only warn once to avoid spam
            if not hasattr(self, '_context_warning_shown'):
                print("[warning] Enhanced prompts enabled but no context provided!")
                self._context_warning_shown = True
        
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)

        image: Image.Image = Image.fromarray(image)
        
        # Enhance prompt with context if enabled
        if self.enable_enhanced_prompts and context:
            prompt = self._format_enhanced_prompt(task_description, context)
            # Always print when enhanced prompts are enabled (for debugging)
            if prompt != task_description:
                print(f"[enhanced-prompt] Step {context.get('timestep', '?')}: Original ({len(task_description)} chars): {task_description[:80]}...")
                print(f"[enhanced-prompt] Step {context.get('timestep', '?')}: Enhanced ({len(prompt)} chars): {prompt[:150]}...")
            # Store context in history for reference (keep only last 3 entries to avoid accumulation)
            if context.get('error_feedback') or context.get('manual_reset_count', 0) > 0:
                context_entry = {
                    'timestep': context.get('timestep', 0),
                    'context': context,
                    'original_prompt': task_description,
                    'enhanced_prompt': prompt
                }
                self.prompt_context_history.append(context_entry)
                # Keep only last 3 entries to prevent history from growing too large
                if len(self.prompt_context_history) > 3:
                    self.prompt_context_history = self.prompt_context_history[-3:]
        else:
            prompt = task_description

        # predict action (7-dof; un-normalize for bridgev2)
        # Debug: verify prompt is being used
        if hasattr(self, '_last_prompt') and self._last_prompt is not None and self._last_prompt != prompt:
            print(f"[prompt-change] Prompt changed at step {context.get('timestep', '?')}")
            from_prompt_preview = self._last_prompt[:100] if len(self._last_prompt) > 100 else self._last_prompt
            to_prompt_preview = prompt[:100] if len(prompt) > 100 else prompt
            print(f"[prompt-change] From: {from_prompt_preview}...")
            print(f"[prompt-change] To: {to_prompt_preview}...")
        self._last_prompt = prompt
        
        inputs = self.processor(prompt, image).to("cuda:0", dtype=torch.bfloat16)
        raw_actions = self.vla.predict_action(**inputs, unnorm_key=self.unnorm_key, do_sample=False)[None]
        # print(f"*** raw actions {raw_actions} ***")

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),  # range [0, 1]; 1 = open; 0 = close
        }

        # process raw_action to obtain the action to be sent to the maniskill2 environment
        action = {}
        action["world_vector"] = raw_action["world_vector"] * self.action_scale
        action_rotation_delta = np.asarray(raw_action["rotation_delta"], dtype=np.float64)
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

        return raw_action, action

    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    def _format_enhanced_prompt(
        self, base_task: str, context: Dict[str, Any]
    ) -> str:
        """
        Format an enhanced prompt with context information.
        Optimized to keep prompt concise and focused.
        
        Args:
            base_task: Base task description
            context: Context dictionary with additional information
            
        Returns:
            Enhanced prompt string (max ~250 chars to avoid token limits)
        """
        # Priority order: base_task > error_feedback > critical_status > attempt_count
        MAX_PROMPT_LENGTH = 250  # Conservative limit to avoid token issues
        
        parts = []
        error_feedback = context.get('error_feedback')
        manual_reset_count = context.get('manual_reset_count', 0)
        info = context.get('info', {})
        timestep = context.get('timestep', 0)
        
        # Always include base task (highest priority)
        parts.append(base_task)
        
        # Add error feedback if available (second highest priority)
        if error_feedback:
            # Truncate feedback if too long
            feedback_text = error_feedback[:100] if len(error_feedback) > 100 else error_feedback
            parts.append(f"\nFEEDBACK: {feedback_text}")
        
        # Add only most critical status info (if space allows)
        if isinstance(info, dict):
            if info.get('moved_wrong_obj') is True:
                parts.append("\nWARNING: Wrong object! Release and find correct one.")
            elif info.get('moved_correct_obj') is True and info.get('src_on_target') is False:
                parts.append("\nSTATUS: Object grasped. Move to target.")
            elif info.get('is_src_obj_grasped') is False and manual_reset_count == 0:
                parts.append("\nSTATUS: Not grasped. Move closer.")
        
        # Add attempt count only if > 1 (to save space)
        if manual_reset_count > 1:
            parts.append(f"\nAttempt #{manual_reset_count + 1}.")
        
        # Format final prompt
        enhanced_prompt = " ".join(parts).strip()
        
        # If still too long, keep only base task + feedback
        if len(enhanced_prompt) > MAX_PROMPT_LENGTH:
            critical_parts = [base_task]
            if error_feedback:
                # Truncate feedback more aggressively
                feedback_short = error_feedback[:80] if len(error_feedback) > 80 else error_feedback
                critical_parts.append(f"\nFEEDBACK: {feedback_short}")
            enhanced_prompt = " ".join(critical_parts).strip()
        
        # Log if prompt is getting long (for debugging)
        if len(enhanced_prompt) > 200:
            print(f"[prompt-warning] Prompt length: {len(enhanced_prompt)} chars (limit: {MAX_PROMPT_LENGTH})")
        
        return enhanced_prompt

    def visualize_epoch(
        self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate([a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1)
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
