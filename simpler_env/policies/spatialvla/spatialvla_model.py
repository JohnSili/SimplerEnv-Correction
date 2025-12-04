from typing import Optional, Sequence, List
import os
import matplotlib.pyplot as plt
import numpy as np
from transforms3d.euler import euler2axangle
from transformers import AutoModel, AutoProcessor
from collections import deque
from PIL import Image
import torch
import torch._dynamo
import cv2 as cv

# Configure torch.compile/dynamo to handle dynamic operations
torch._dynamo.config.capture_dynamic_output_shape_ops = True
torch._dynamo.config.suppress_errors = True

from simpler_env.utils.action.action_ensemble import ActionEnsembler


class SpatialVLAInference:
    def __init__(
        self,
        saved_model_path: str = "IPEC-COMMUNITY/spatialvla-4b-224-pt",
        unnorm_key: Optional[str] = None,
        policy_setup: str = "widowx_bridge",
        exec_horizon: int = 1,
        image_size: list[int] = [224, 224],
        action_scale: float = 1.0,
        action_ensemble_temp: float = -0.8,
    ) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if policy_setup == "widowx_bridge":
            unnorm_key = "bridge_orig/1.0.0" if unnorm_key is None else unnorm_key
            action_ensemble = True
            self.sticky_gripper_num_repeat = 1
        elif policy_setup == "google_robot":
            unnorm_key = (
                "fractal20220817_data/0.1.0" if unnorm_key is None else unnorm_key
            )
            action_ensemble = True
            self.sticky_gripper_num_repeat = 10
        else:
            raise NotImplementedError(
                f"Policy setup {policy_setup} not supported for octo models. The other datasets can be found in the huggingface config.json file."
            )
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        self.processor = AutoProcessor.from_pretrained(
            saved_model_path, trust_remote_code=True
        )
        self.vla = (
            AutoModel.from_pretrained(
                saved_model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            .eval()
            .cuda()
        )

        self.image_size = image_size
        self.action_scale = action_scale
        self.obs_horizon = (self.processor.num_obs_steps - 1) * self.processor.obs_delta + 1
        self.obs_interval = self.processor.obs_delta
        self.pred_action_horizon = self.processor.action_chunk_size
        self.image_history = deque(maxlen=self.obs_horizon)
        self.exec_horizon = exec_horizon

        # Action plan for executing predicted action sequence
        self.action_plan = deque(maxlen=self.pred_action_horizon)

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.action_ensemble = action_ensemble
        self.action_ensemble_temp = action_ensemble_temp

        if self.action_ensemble:
            self.action_ensembler = ActionEnsembler(
                self.pred_action_horizon, self.action_ensemble_temp
            )
        else:
            self.action_ensembler = None

        self.task = None
        self.task_description = None
        self._debug_step = 0

    def reset(self, task_description: str) -> None:
        self.image_history.clear()
        self.action_plan.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.task_description = task_description
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None
        self._debug_step = 0

    def step(
        self, image: np.ndarray, task_description: Optional[str] = None, *args, **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Input:
            image: np.ndarray of shape (H, W, 3), uint8
            task_description: Optional[str], task description; if different from previous task description, policy state is reset
        Output:
            raw_action: dict; raw policy action output
            action: dict; processed action to be sent to the maniskill2 environment, with the following keys:
                - 'world_vector': np.ndarray of shape (3,), xyz translation of robot end-effector
                - 'rot_axangle': np.ndarray of shape (3,), axis-angle representation of end-effector rotation
                - 'gripper': np.ndarray of shape (1,), gripper action
                - 'terminate_episode': np.ndarray of shape (1,), 1 if episode should be terminated, 0 otherwise
        """
        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        assert image.dtype == np.uint8
        image = self._resize_image(image)
        self._add_image_to_history(image)
        images: List[Image.Image] = self._obtain_image_history()
        prompt = task_description

        # predict action (7-dof; un-normalize for bridgev2)
        inputs = self.processor(images=images, text=prompt, unnorm_key=self.unnorm_key, return_tensors="pt", do_normalize=False)
        
        # Convert BatchFeature to dict - processor returns BatchFeature with data dict
        if hasattr(inputs, 'data'):
            inputs = inputs.data
        elif not isinstance(inputs, dict):
            inputs = dict(inputs)
        
        # Ensure pixel_values is a tensor, not a list
        # Processor may return pixel_values as a list when processing multiple images
        if 'pixel_values' in inputs and isinstance(inputs['pixel_values'], list):
            if len(inputs['pixel_values']) > 0:
                if isinstance(inputs['pixel_values'][0], torch.Tensor):
                    inputs['pixel_values'] = torch.stack(inputs['pixel_values'])
                elif isinstance(inputs['pixel_values'][0], np.ndarray):
                    inputs['pixel_values'] = torch.from_numpy(np.stack(inputs['pixel_values']))
        
        # Move all tensors to GPU
        processed_inputs = {}
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                processed_inputs[key] = value.cuda() if not value.is_cuda else value
            elif isinstance(value, np.ndarray):
                processed_inputs[key] = torch.from_numpy(value).cuda()
            else:
                processed_inputs[key] = value
        inputs = processed_inputs
        
        # If action plan is empty, predict new action sequence
        if not self.action_plan:
            with torch.no_grad():
                if hasattr(self.processor, "action_tokenizer"):
                    generation_outputs = self.vla.predict_action(inputs)
                    raw_actions = self.processor.decode_actions(
                        generation_outputs=generation_outputs,
                        unnorm_key=self.unnorm_key,
                    )["actions"]
                else:
                    raw_actions = self.vla.predict_action(**inputs)["actions"]
                    raw_actions = raw_actions.cpu().numpy()
            
            # Ensure raw_actions is numpy array with correct shape
            if isinstance(raw_actions, torch.Tensor):
                raw_actions = raw_actions.cpu().numpy()
            
            # Debug: print raw actions shape and first few actions
            if not hasattr(self, '_debug_step'):
                self._debug_step = 0
            if self._debug_step < 3:
                print(f"\n🔍 DEBUG Step {self._debug_step}:")
                print(f"  raw_actions shape: {raw_actions.shape}")
                print(f"  raw_actions (first 2):")
                for i, action in enumerate(raw_actions[:2]):
                    print(f"    [{i}] world_vector={action[:3]}, rotation={action[3:6]}, gripper={action[6]}")
                self._debug_step += 1
            
            # raw_actions shape: (action_chunk_size, 7) for action_chunk_size=4
            # Apply action ensemble to first action only (as in original implementation)
            # The ensemble averages over previous predictions for the same timestep
            if self.action_ensemble and raw_actions.shape[0] > 0:
                # Apply ensemble only to the first action in the chunk
                # This matches the original GitHub implementation pattern
                ensemble_first_action = self.action_ensembler.ensemble_action(raw_actions[0])
                raw_actions[0] = ensemble_first_action
            
            # Add actions to plan (execute exec_horizon actions from predicted sequence)
            actions_to_add = raw_actions[:self.exec_horizon]
            if hasattr(self, '_debug_step') and self._debug_step < 3:
                print(f"DEBUG: Adding {len(actions_to_add)} actions to plan")
                print(f"DEBUG: Actions to add:\n{actions_to_add}")
            self.action_plan.extend(actions_to_add)
        
        # Get next action from plan
        raw_actions_current = self.action_plan.popleft()
        
        # Debug: check action plan state
        if hasattr(self, '_debug_step') and self._debug_step < 3:
            print(f"DEBUG: Action plan length: {len(self.action_plan)}, current action: {raw_actions_current[:3]}")
        
        raw_action = {
            "world_vector": np.array(raw_actions_current[:3]),
            "rotation_delta": np.array(raw_actions_current[3:6]),
            "open_gripper": np.array(
                raw_actions_current[6:7]
            ),  # range [0, 1]; 1 = open; 0 = close
        }

        # process raw_action to obtain the action to be sent to the maniskill2 environment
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
            action["gripper"] = 0
            current_gripper_action = raw_action["open_gripper"]
            if self.previous_gripper_action is None:
                relative_gripper_action = np.array([0])
                self.previous_gripper_action = current_gripper_action
            else:
                relative_gripper_action = self.previous_gripper_action - current_gripper_action
            # fix a bug in the SIMPLER code here
            # self.previous_gripper_action = current_gripper_action

            if np.abs(relative_gripper_action) > 0.5 and (not self.sticky_action_is_on):
                self.sticky_action_is_on = True
                self.sticky_gripper_action = relative_gripper_action
                self.previous_gripper_action = current_gripper_action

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

    def _add_image_to_history(self, image: np.ndarray) -> None:
        if len(self.image_history) == 0:
            self.image_history.extend([image] * self.obs_horizon)
        else:
            self.image_history.append(image)

    def _obtain_image_history(self) -> List[Image.Image]:
        image_history = list(self.image_history)
        images = image_history[:: self.obs_interval]
        images = [Image.fromarray(image).convert("RGB") for image in images]
        return images

    def visualize_epoch(
        self,
        predicted_raw_actions: Sequence[np.ndarray],
        images: Sequence[np.ndarray],
        save_path: str,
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
                np.concatenate(
                    [a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1
                )
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(
                pred_actions[:, action_dim], label="predicted action"
            )
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
