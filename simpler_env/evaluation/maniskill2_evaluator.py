"""
Evaluate a model on ManiSkill2 environment.
"""

import os
import copy
import json

import numpy as np
from transforms3d.euler import quat2euler

from simpler_env.utils.env.env_builder import (
    build_maniskill2_env,
    get_robot_control_mode,
)
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.utils.visualization import write_interval_video, write_video


def create_text_overlay(images, instruction_history, task_descriptions):
    """
    Создает текстовый оверлей для каждого кадра видео, показывающий текущую инструкцию
    и историю изменений с фидбеками.
    
    Args:
        images: список изображений
        instruction_history: список (timestep, instruction, feedback) кортежей
        task_descriptions: список инструкций для каждого кадра
    
    Returns:
        dict с ключами 'texts', 'position', 'font_size'
    """
    if not images:
        return None
    
    texts_per_frame = []
    
    # Создаем словарь для быстрого доступа к изменениям по timestep
    history_dict = {step: (instr, fb) for step, instr, fb in instruction_history}
    
    # Определяем текущую инструкцию и фидбек для каждого кадра
    # Используем task_descriptions для получения актуальной инструкции на каждом шаге
    current_instruction = task_descriptions[0] if task_descriptions else "N/A"
    current_feedback = None
    
    for frame_idx in range(len(images)):
        frame_text_lines = []
        
        # Получаем инструкцию для этого кадра
        if frame_idx < len(task_descriptions):
            current_instruction = task_descriptions[frame_idx]
        
        # Проверяем, было ли изменение на этом шаге (timestep = frame_idx)
        if frame_idx in history_dict:
            current_instruction, current_feedback = history_dict[frame_idx]
        else:
            # Ищем последнее изменение до этого шага
            for step, instr, fb in reversed(instruction_history):
                if step <= frame_idx:
                    current_instruction = instr
                    current_feedback = fb
                    break
        
        # Добавляем текущую инструкцию
        frame_text_lines.append(f"Step: {frame_idx}")
        frame_text_lines.append("")
        frame_text_lines.append("Instruction:")
        # Разбиваем длинную инструкцию на несколько строк
        max_line_length = 50
        instruction_words = current_instruction.split()
        current_line = ""
        for word in instruction_words:
            if len(current_line) + len(word) + 1 <= max_line_length:
                current_line += (word + " ") if current_line else word
            else:
                if current_line:
                    frame_text_lines.append(current_line.strip())
                current_line = word
        if current_line:
            frame_text_lines.append(current_line.strip())
        
        # Добавляем фидбек, если есть
        if current_feedback:
            frame_text_lines.append("")
            frame_text_lines.append("Feedback:")
            # Разбиваем длинный фидбек на несколько строк
            feedback_words = current_feedback.split()
            current_line = ""
            for word in feedback_words:
                if len(current_line) + len(word) + 1 <= max_line_length:
                    current_line += (word + " ") if current_line else word
                else:
                    if current_line:
                        frame_text_lines.append(current_line.strip())
                    current_line = word
            if current_line:
                frame_text_lines.append(current_line.strip())
        
        # Показываем историю изменений (последние 2-3 изменения)
        if instruction_history:
            frame_text_lines.append("")
            frame_text_lines.append("History:")
            # Находим последние изменения до текущего шага
            recent_changes = [h for h in instruction_history if h[0] <= frame_idx]
            for step, instr, fb in recent_changes[-3:]:  # Последние 3 изменения
                change_text = f"  Step {step}: {instr[:40]}..."
                if fb:
                    change_text += f" [FB: {fb[:30]}...]"
                frame_text_lines.append(change_text)
        
        texts_per_frame.append(frame_text_lines)
    
    return {
        'texts': texts_per_frame,
        'position': (10, 10),
        'font_size': 16,
    }


def run_maniskill2_eval_single_episode(
    model,
    ckpt_path,
    robot_name,
    env_name,
    scene_name,
    robot_init_x,
    robot_init_y,
    robot_init_quat,
    control_mode,
    obj_init_x=None,
    obj_init_y=None,
    obj_episode_id=None,
    additional_env_build_kwargs=None,
    rgb_overlay_path=None,
    obs_camera_name=None,
    control_freq=3,
    sim_freq=513,
    max_episode_steps=80,
    instruction=None,
    enable_raytracing=False,
    additional_env_save_tags=None,
    logging_dir="./results",
    manual_reset_interval=None,
    manual_reset_limit=None,
    auto_feedback=None,
    auto_instruction=None,
):
    if additional_env_build_kwargs is None:
        additional_env_build_kwargs = {}

    # Create environment
    kwargs = dict(
        obs_mode="rgbd",
        robot=robot_name,
        sim_freq=sim_freq,
        control_mode=control_mode,
        control_freq=control_freq,
        max_episode_steps=max_episode_steps,
        scene_name=scene_name,
        camera_cfgs={"add_segmentation": True},
        rgb_overlay_path=rgb_overlay_path,
    )
    if enable_raytracing:
        ray_tracing_dict = {"shader_dir": "rt"}
        ray_tracing_dict.update(additional_env_build_kwargs)
        # put raytracing dict keys before other keys for compatibility with existing result naming and metric calculation
        additional_env_build_kwargs = ray_tracing_dict
    env = build_maniskill2_env(
        env_name,
        **additional_env_build_kwargs,
        **kwargs,
    )
    base_env = env.unwrapped
    # __import__('ipdb').set_trace()
    # initialize environment
    env_reset_options = {
        "robot_init_options": {
            "init_xy": np.array([robot_init_x, robot_init_y]),
            "init_rot_quat": robot_init_quat,
        }
    }
    if obj_init_x is not None:
        assert obj_init_y is not None
        obj_variation_mode = "xy"
        env_reset_options["obj_init_options"] = {
            "init_xy": np.array([obj_init_x, obj_init_y]),
        }
    else:
        assert obj_episode_id is not None
        obj_variation_mode = "episode"
        env_reset_options["obj_init_options"] = {
            "episode_id": obj_episode_id,
        }
    obs, _ = env.reset(options=env_reset_options)
    initial_agent_state = copy.deepcopy(base_env.agent.get_state())
    # for long-horizon environments, we check if the current subtask is the final subtask
    is_final_subtask = base_env.is_final_subtask()

    # Obtain language instruction
    if instruction is not None:
        task_description = instruction
    else:
        # get default language instruction
        task_description = base_env.get_language_instruction()
    print(task_description)

    # Initialize logging
    image = get_image_from_maniskill2_obs_dict(base_env, obs, camera_name=obs_camera_name)
    images = [image]
    predicted_actions = []
    predicted_terminated, done, truncated = False, False, False

    # Initialize model
    model.reset(task_description)

    timestep = 0
    manual_reset_count = 0
    success = "failure"
    # action_ensemble = model.action_ensemble_temp  if hasattr(model, "action_ensemble") else "none"
    
    # Записываем начальную инструкцию в историю
    instruction_history = [(0, task_description, None)]
    current_feedback = None

    # Step the environment
    task_descriptions = []
    info = {}  # Initialize info dictionary before loop
    interrupted = False
    video_path = None
    interrupted_exc: KeyboardInterrupt | None = None

    def save_episode_outputs(current_info, segment_suffix=None):
        episode_stats_local = (
            current_info.get("episode_stats", {}) if isinstance(current_info, dict) else {}
        )

        env_save_name = env_name
        for k, v in additional_env_build_kwargs.items():
            env_save_name = env_save_name + f"_{k}_{v}"
        if additional_env_save_tags is not None:
            env_save_name = env_save_name + f"_{additional_env_save_tags}"
        if obj_variation_mode == "xy":
            video_name = f"{success}_obj_{obj_init_x}_{obj_init_y}"
        elif obj_variation_mode == "episode":
            video_name = f"{success}_obj_episode_{obj_episode_id}"
        else:
            video_name = f"{success}_obj"
        for k, v in episode_stats_local.items():
            video_name = video_name + f"_{k}_{v}"
        if segment_suffix is not None:
            video_name = video_name + f"_segment_{segment_suffix}"
        video_name = video_name + ".mp4"
        if rgb_overlay_path is not None:
            rgb_overlay_path_str = os.path.splitext(os.path.basename(rgb_overlay_path))[0]
        else:
            rgb_overlay_path_str = "None"
        r, p, y = quat2euler(robot_init_quat)
        video_path_local = f"{scene_name}/{control_mode}/{env_save_name}/rob_{robot_init_x}_{robot_init_y}_rot_{r:.3f}_{p:.3f}_{y:.3f}_rgb_overlay_{rgb_overlay_path_str}/{video_name}"
        video_path_local = os.path.join(logging_dir, video_path_local)
        
        # Создаем текстовый оверлей для каждого кадра
        text_overlay = create_text_overlay(images, instruction_history, task_descriptions)
        write_video(video_path_local, images, fps=5, text_overlay=text_overlay)

        action_path = video_path_local.replace(".mp4", ".png")
        action_root = os.path.dirname(action_path) + "/actions/"
        os.makedirs(action_root, exist_ok=True)
        action_path = action_root + os.path.basename(action_path)
        if predicted_actions:
            model.visualize_epoch(predicted_actions, images, save_path=action_path)
        else:
            print("[warning] Skipping action visualization; no actions recorded.")
        
        # Сохраняем действия в JSON для последующей визуализации траекторий
        actions_json_path = video_path_local.replace(".mp4", "_actions.json")
        if predicted_actions:
            # Конвертируем действия в сериализуемый формат
            actions_serializable = []
            for action in predicted_actions:
                action_dict = {}
                for key, value in action.items():
                    if isinstance(value, np.ndarray):
                        action_dict[key] = value.tolist()
                    elif isinstance(value, (np.integer, np.floating)):
                        action_dict[key] = float(value)
                    else:
                        action_dict[key] = value
                actions_serializable.append(action_dict)
            
            with open(actions_json_path, 'w') as f:
                json.dump({
                    "actions": actions_serializable,
                    "instruction_history": instruction_history,
                    "task_descriptions": task_descriptions,
                }, f, indent=2)
        
        return video_path_local

    try:
        while not (predicted_terminated or truncated):
            # step the model; "raw_action" is raw model action output; "action" is the processed action to be sent into maniskill env
            step_kwargs = {}
            agent_obs = obs.get("agent") if isinstance(obs, dict) else None
            
            # Prepare context for enhanced prompts (use previous info if available)
            context = {
                "info": info if info else {},  # Use previous info or empty dict
                "timestep": timestep,
                "manual_reset_count": manual_reset_count,
            }
            
            # Add error feedback from previous manual reset if available
            if hasattr(model, 'prompt_context_history') and model.prompt_context_history:
                last_context_entry = model.prompt_context_history[-1]
                if isinstance(last_context_entry, dict):
                    last_context = last_context_entry.get('context', {})
                    if isinstance(last_context, dict) and 'error_feedback' in last_context:
                        context["error_feedback"] = last_context["error_feedback"]
            
            if isinstance(agent_obs, dict) and "eef_pos" in agent_obs:
                eef_pos = agent_obs["eef_pos"]
                step_kwargs["eef_pos"] = eef_pos
                context["eef_pos"] = eef_pos
            
            # Add context to step_kwargs for enhanced prompts
            step_kwargs["context"] = context
            
            raw_action, action = model.step(image, task_description, **step_kwargs)
            predicted_actions.append(raw_action)
            predicted_terminated = bool(action["terminate_episode"][0] > 0)
            if predicted_terminated:
                if not is_final_subtask:
                    # advance the environment to the next subtask
                    predicted_terminated = False
                    base_env.advance_to_next_subtask()

            obs, reward, done, truncated, info = env.step(
                np.concatenate(
                    [action["world_vector"], action["rot_axangle"], action["gripper"]]
                ),
            )

            success = "success" if done else "failure"
            new_task_description = base_env.get_language_instruction()
            if new_task_description != task_description:
                task_description = new_task_description
                print(task_description)
                # Записываем изменение инструкции
                instruction_history.append((timestep, task_description, current_feedback))
            is_final_subtask = base_env.is_final_subtask()

            print(timestep, info)

            image = get_image_from_maniskill2_obs_dict(
                base_env, obs, camera_name=obs_camera_name
            )
            images.append(image)
            task_descriptions.append(task_description)
            timestep += 1

            if (
                manual_reset_interval
                and not done
                and not truncated
                and timestep % manual_reset_interval == 0
            ):
                manual_reset_count += 1
                if (
                    manual_reset_limit is not None
                    and manual_reset_count > manual_reset_limit
                ):
                    print(
                        f"[manual-reset] Limit {manual_reset_limit} reached; terminating episode early."
                    )
                    break
                
                # Save intermediate segment video before correction
                print(f"[manual-correction] Saving intermediate segment video at step {timestep}...")
                segment_video_path = save_episode_outputs(info, segment_suffix=f"{manual_reset_count}")
                print(f"[manual-correction] Intermediate segment video saved to: {segment_video_path}")
                print("[manual-correction] Please review the video, then press Enter to continue...")
                try:
                    input()
                except EOFError:
                    pass
                
                # IMPORTANT: Do NOT reset the environment - continue from current state
                # Use the last image (current state) for correction
                # This preserves any progress made (e.g., object partially moved)
                print(f"[manual-correction] Continuing from current state at step {timestep} (no environment reset).")
                print(f"[manual-correction] Using last frame for correction with feedback.")
                
                # Collect feedback for enhanced prompts
                error_feedback = None
                new_instruction = ""
                
                # Use automatic feedback if provided
                if auto_feedback is not None:
                    import json
                    # Check if it's a JSON file path
                    if os.path.exists(auto_feedback):
                        with open(auto_feedback, 'r') as f:
                            feedback_data = json.load(f)
                            # Get feedback for current reset count (1-indexed) or step
                            if isinstance(feedback_data, dict):
                                # Try reset count first, then step
                                error_feedback = feedback_data.get(f"reset_{manual_reset_count}") or feedback_data.get(f"step_{timestep}") or feedback_data.get("default")
                            elif isinstance(feedback_data, list):
                                # List of feedbacks, use index based on reset count
                                if manual_reset_count <= len(feedback_data):
                                    error_feedback = feedback_data[manual_reset_count - 1]
                    else:
                        # Direct string feedback
                        error_feedback = auto_feedback
                    print(f"[auto-feedback] Using automatic feedback: {error_feedback}")
                else:
                    # Manual input
                    print("\n" + "="*60)
                    print("MANUAL CORRECTION:")
                    print("="*60)
                    print("1. FEEDBACK: Brief description of what went wrong")
                    print("   (e.g., 'Gripper too far from object', 'Approached from wrong angle')")
                    print("   This will be applied to the LAST frame to generate corrected action.")
                    try:
                        error_feedback_input = input(
                            "\nEnter feedback (optional, press Enter to skip): "
                        ).strip()
                        if error_feedback_input:
                            error_feedback = error_feedback_input
                    except EOFError:
                        pass
                
                # Use automatic instruction if provided
                if auto_instruction is not None:
                    new_instruction = auto_instruction
                    print(f"[auto-instruction] Using automatic instruction: {new_instruction}")
                elif auto_feedback is None:
                    # Only ask for instruction if not using auto mode
                    print("\n2. NEW INSTRUCTION: Improved task description")
                    print("   (e.g., 'First move left to carrot, then grasp from above')")
                    print("   Leave blank to keep current instruction.")
                    try:
                        new_instruction = input(
                            "\nEnter new instruction (or press Enter to keep current): "
                        ).strip()
                    except EOFError:
                        new_instruction = ""
                
                if auto_feedback is None:
                    print("="*60 + "\n")
                if new_instruction:
                    task_description = new_instruction
                    # Update task description in model without full reset
                    if hasattr(model, 'task_description'):
                        model.task_description = task_description
                
                # Обновляем текущий фидбек и записываем в историю
                if error_feedback:
                    current_feedback = error_feedback
                    # Записываем изменение с фидбеком
                    instruction_history.append((timestep, task_description, current_feedback))
                elif new_instruction:
                    # Если изменилась инструкция без фидбека, тоже записываем (сбрасываем фидбек)
                    current_feedback = None
                    instruction_history.append((timestep, task_description, None))
                
                # Clear error feedback warning flag so we can see new warnings
                if hasattr(model, '_context_warning_shown'):
                    delattr(model, '_context_warning_shown')
                
                # Prepare context with feedback for immediate application to last frame
                correction_context = {
                    "info": info if info else {},
                    "timestep": timestep,
                    "manual_reset_count": manual_reset_count,
                }
                if error_feedback:
                    correction_context["error_feedback"] = error_feedback
                    # Store in history for future steps
                    if hasattr(model, 'prompt_context_history'):
                        model.prompt_context_history.append({
                            'timestep': timestep,
                            'context': correction_context,
                            'original_prompt': task_description,
                        })
                        print(f"[manual-correction] Stored error feedback: {error_feedback}")
                        print(f"[manual-correction] New instruction: {task_description}")
                
                # Apply correction immediately to the LAST frame (current state)
                # This generates a corrected action based on feedback without resetting
                print(f"[manual-correction] Applying feedback to last frame to generate corrected action...")
                step_kwargs_correction = {"context": correction_context}
                # Get current agent observation for eef_pos
                current_agent_obs = obs.get("agent") if isinstance(obs, dict) else None
                if isinstance(current_agent_obs, dict) and "eef_pos" in current_agent_obs:
                    step_kwargs_correction["eef_pos"] = current_agent_obs["eef_pos"]
                
                # Generate corrected action using last image with feedback
                raw_action_corrected, action_corrected = model.step(
                    image, task_description, **step_kwargs_correction
                )
                predicted_actions.append(raw_action_corrected)
                predicted_terminated = bool(action_corrected["terminate_episode"][0] > 0)
                
                # Execute the corrected action
                obs, reward, done, truncated, info = env.step(
                    np.concatenate(
                        [action_corrected["world_vector"], action_corrected["rot_axangle"], action_corrected["gripper"]]
                    ),
                )
                
                success = "success" if done else "failure"
                new_task_description = base_env.get_language_instruction()
                if new_task_description != task_description:
                    task_description = new_task_description
                    print(task_description)
                is_final_subtask = base_env.is_final_subtask()
                
                print(timestep, info)
                
                # Get new observation after corrected action
                image = get_image_from_maniskill2_obs_dict(
                    base_env, obs, camera_name=obs_camera_name
                )
                images.append(image)
                task_descriptions.append(task_description)
                timestep += 1
                
                # Continue with normal loop (don't skip iteration)
                continue
    except KeyboardInterrupt as exc:
        interrupted = True
        interrupted_exc = exc
        print("\n[interrupt] KeyboardInterrupt received; saving partial episode.")
    finally:
        last_info = info if info else {}
        video_path = save_episode_outputs(last_info)

    if interrupted:
        print(f"[interrupt] Partial video saved to: {video_path}")
        if interrupted_exc is not None:
            raise interrupted_exc
        raise KeyboardInterrupt

    return success == "success"


def maniskill2_evaluator(model, args):
    control_mode = get_robot_control_mode(args.robot, args.policy_model)
    success_arr = []

    # run inference
    for robot_init_x in args.robot_init_xs:
        for robot_init_y in args.robot_init_ys:
            for robot_init_quat in args.robot_init_quats:
                kwargs = dict(
                    model=model,
                    ckpt_path=args.ckpt_path,
                    robot_name=args.robot,
                    env_name=args.env_name,
                    scene_name=args.scene_name,
                    robot_init_x=robot_init_x,
                    robot_init_y=robot_init_y,
                    robot_init_quat=robot_init_quat,
                    control_mode=control_mode,
                    additional_env_build_kwargs=args.additional_env_build_kwargs,
                    rgb_overlay_path=args.rgb_overlay_path,
                    control_freq=args.control_freq,
                    sim_freq=args.sim_freq,
                    max_episode_steps=args.max_episode_steps,
                    enable_raytracing=args.enable_raytracing,
                    additional_env_save_tags=args.additional_env_save_tags,
                    obs_camera_name=args.obs_camera_name,
                    logging_dir=args.logging_dir,
                    manual_reset_interval=getattr(args, "manual_reset_interval", None),
                    manual_reset_limit=getattr(args, "manual_reset_limit", None),
                    auto_feedback=getattr(args, "auto_feedback", None),
                    auto_instruction=getattr(args, "auto_instruction", None),
                )
                if args.obj_variation_mode == "xy":
                    for obj_init_x in args.obj_init_xs:
                        for obj_init_y in args.obj_init_ys:
                            success_arr.append(
                                run_maniskill2_eval_single_episode(
                                    obj_init_x=obj_init_x,
                                    obj_init_y=obj_init_y,
                                    **kwargs,
                                )
                            )
                elif args.obj_variation_mode == "episode":
                    for obj_episode_id in range(
                        args.obj_episode_range[0], args.obj_episode_range[1]
                    ):
                        success_arr.append(
                            run_maniskill2_eval_single_episode(
                                obj_episode_id=obj_episode_id, **kwargs
                            )
                        )
                else:
                    raise NotImplementedError()

    return success_arr
