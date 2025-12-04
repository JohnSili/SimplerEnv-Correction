"""
Utility functions for requesting correction feedback from Vision Language Models (VLM).
Supports OpenAI GPT-4V, Anthropic Claude Vision APIs, and local VLM models.
"""

import os
import base64
from typing import Optional, Dict, Any, Tuple, List
from pathlib import Path
import numpy as np
from PIL import Image
import io


def request_vlm_correction_from_trajectory(
    trajectory: List[Dict],
    image: np.ndarray,
    prompt_file_path: str,
    vlm_provider: str = "local",
    model_name: Optional[str] = None,
) -> Optional[str]:
    processed_data = _process_trajectory(trajectory)
    error_feedback, new_instruction = request_vlm_with_prompt_file(
        image, prompt_file_path, vlm_provider, model_name
    )
    return new_instruction if new_instruction else error_feedback


def _process_trajectory(trajectory: List[Dict]) -> Dict[str, Any]:
    if not trajectory:
        return {}
    last_action = trajectory[-1]
    return {
        "last_world_vec": last_action.get("world_vector", [0, 0, 0]),
        "last_gripper": last_action.get("gripper", [0]),
        "trajectory_length": len(trajectory),
    }


def request_vlm_with_prompt_file(
    image: np.ndarray,
    prompt_file_path: str,
    vlm_provider: str = "local",
    model_name: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:

    # Load prompt from file
    try:
        prompt_path = Path(prompt_file_path)
        if not prompt_path.exists():
            print(f"[vlm-correction] Prompt file not found: {prompt_file_path}")
            return None, None
        
        with open(prompt_path, 'r', encoding='utf-8') as f:
            prompt = f.read().strip()
        
        print(f"[vlm-correction] Loaded prompt from: {prompt_file_path}")
        print(f"[vlm-correction] Prompt length: {len(prompt)} characters")
        
    except Exception as e:
        print(f"[vlm-correction] Error loading prompt file: {e}")
        return None, None
    
    # Convert image to PIL Image
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    # Request from VLM based on provider
    if vlm_provider == "openai":
        return _request_openai_correction(pil_image, prompt, model_name)
    elif vlm_provider == "anthropic":
        return _request_anthropic_correction(pil_image, prompt, model_name)
    elif vlm_provider == "local":
        return _request_local_vlm(pil_image, prompt, model_name)
    else:
        raise ValueError(f"Unknown VLM provider: {vlm_provider}")


def request_local_vlm_correction(
    image: np.ndarray,
    task_description: str,
    info: Dict[str, Any],
    timestep: int,
    manual_reset_count: int = 0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Simple local VLM correction based on context analysis (rule-based).
    No external API calls, works offline.
    
    Args:
        image: Current observation image (H, W, 3) as numpy array (uint8)
        task_description: Current task description
        info: Dictionary with success metrics
        timestep: Current timestep
        manual_reset_count: Number of previous manual corrections
        
    Returns:
        Tuple of (error_feedback, new_instruction)
    """
    error_feedback = None
    new_instruction = None
    
    # Analyze context and generate feedback based on rules
    if isinstance(info, dict):
        # Check if object is not grasped
        if info.get('is_src_obj_grasped') is False:
            error_feedback = "The gripper is not close enough to the object. Move closer and position gripper above the object before closing."
            if "grasp" in task_description.lower() or "pick" in task_description.lower():
                new_instruction = f"First, move the gripper directly above the object. Then lower it close to the object. Finally, close the gripper to grasp it."
        
        # Check if wrong object is being manipulated
        elif info.get('moved_wrong_obj') is True:
            error_feedback = "You are manipulating the wrong object. Release it and identify the correct target object."
            new_instruction = f"Release the current object. Identify the correct target object, then {task_description.lower()}"
        
        # Check if object is grasped but not on target
        elif info.get('moved_correct_obj') is True and info.get('src_on_target') is False:
            error_feedback = "Object is grasped but not placed on target. Move carefully to the target location."
            if "place" in task_description.lower() or "put" in task_description.lower():
                new_instruction = f"Carefully move the grasped object to the target location and place it gently."
        
        # Check if object is on target
        elif info.get('src_on_target') is True:
            error_feedback = "Object is on target. Task may be complete or needs final adjustment."
    
    # If many attempts, suggest different strategy
    if manual_reset_count > 2:
        if not error_feedback:
            error_feedback = "Previous attempts were not successful. Try a different approach or slower movements."
        if not new_instruction:
            new_instruction = f"Slow down and be more precise. {task_description}"
    
    # If running for many steps without progress
    if timestep > 40 and not info.get('src_on_target'):
        if not error_feedback:
            error_feedback = "Task is taking too long. Slow down movements and focus on precision."
    
    return error_feedback, new_instruction


def request_vlm_correction(
    image: np.ndarray,
    task_description: str,
    info: Dict[str, Any],
    timestep: int,
    manual_reset_count: int = 0,
    vlm_provider: str = "local",  # "local", "openai", or "anthropic"
    model_name: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Request correction feedback from a Vision Language Model (VLM) based on current state.
    
    Args:
        image: Current observation image (H, W, 3) as numpy array (uint8)
        task_description: Current task description
        info: Dictionary with success metrics (is_src_obj_grasped, moved_correct_obj, etc.)
        timestep: Current timestep
        manual_reset_count: Number of previous manual corrections
        vlm_provider: VLM provider ("local", "openai", or "anthropic")
        model_name: Specific model name (e.g., "gpt-4-vision-preview", "claude-3-opus-20240229")
        
    Returns:
        Tuple of (error_feedback, new_instruction):
        - error_feedback: Description of what went wrong (None if not provided)
        - new_instruction: Improved task description (None if not provided)
    """
    
    # Use local VLM (rule-based, no API calls)
    if vlm_provider == "local":
        return request_local_vlm_correction(
            image, task_description, info, timestep, manual_reset_count
        )
    
    # Convert numpy image to PIL Image for API calls
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        pil_image = Image.fromarray(image)
    else:
        pil_image = image
    
    # Prepare context information for VLM
    context_info = _format_context_for_vlm(info, timestep, manual_reset_count)
    
    # Create prompt for VLM
    vlm_prompt = _create_correction_prompt(task_description, context_info)
    
    # Request correction from VLM API
    if vlm_provider == "openai":
        return _request_openai_correction(pil_image, vlm_prompt, model_name)
    elif vlm_provider == "anthropic":
        return _request_anthropic_correction(pil_image, vlm_prompt, model_name)
    else:
        raise ValueError(f"Unknown VLM provider: {vlm_provider}. Use 'local', 'openai', or 'anthropic'")


def _format_context_for_vlm(
    info: Dict[str, Any],
    timestep: int,
    manual_reset_count: int
) -> str:
    """Format context information for VLM prompt."""
    context_parts = []
    
    if isinstance(info, dict):
        if info.get('is_src_obj_grasped') is False:
            context_parts.append("The object has NOT been grasped yet.")
        elif info.get('moved_correct_obj') is True and info.get('src_on_target') is False:
            context_parts.append("The object has been grasped but is NOT on the target location.")
        elif info.get('moved_wrong_obj') is True:
            context_parts.append("WARNING: The robot is manipulating the WRONG object!")
        elif info.get('src_on_target') is True:
            context_parts.append("The object is on the target location.")
    
    if manual_reset_count > 0:
        context_parts.append(f"This is attempt #{manual_reset_count + 1}.")
    
    if timestep > 30:
        context_parts.append(f"The task has been running for {timestep} steps.")
    
    return " ".join(context_parts) if context_parts else "No specific status information available."


def _create_correction_prompt(task_description: str, context_info: str) -> str:
    """Create prompt for VLM to generate correction feedback."""
    prompt = f"""You are analyzing a robot manipulation task. The robot is trying to: {task_description}

Current status: {context_info}

Please analyze the current image and provide:
1. FEEDBACK: A brief description (1-2 sentences) of what went wrong or what needs to be corrected.
   Focus on specific issues like gripper position, approach angle, object location, etc.
   If everything looks good, say "No major issues detected."

2. IMPROVED INSTRUCTION: An improved task description that would help the robot succeed.
   This should be more specific and actionable than the original instruction.
   If the original instruction is already good, say "Keep current instruction."

Format your response as:
FEEDBACK: [your feedback here]
INSTRUCTION: [your improved instruction here, or "Keep current instruction"]

Be concise and specific."""
    
    return prompt


def _request_openai_correction(
    image: Image.Image,
    prompt: str,
    model_name: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """
    Request correction from OpenAI GPT-4V.
    
    Requires OPENAI_API_KEY environment variable.
    """
    try:
        from openai import OpenAI
    except ImportError:
        print("[vlm-correction] OpenAI library not installed. Install with: pip install openai")
        return None, None
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("[vlm-correction] OPENAI_API_KEY not set. Skipping VLM correction.")
        return None, None
    
    if model_name is None:
        model_name = "gpt-4-vision-preview"
    
    # Convert image to base64
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    try:
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            max_tokens=300
        )
        
        response_text = response.choices[0].message.content
        
        # Parse response
        error_feedback, new_instruction = _parse_vlm_response(response_text)
        
        print(f"[vlm-correction] OpenAI {model_name} response:")
        if error_feedback:
            print(f"  FEEDBACK: {error_feedback}")
        if new_instruction:
            print(f"  INSTRUCTION: {new_instruction}")
        
        return error_feedback, new_instruction
        
    except Exception as e:
        print(f"[vlm-correction] Error requesting OpenAI correction: {e}")
        return None, None


def _request_anthropic_correction(
    image: Image.Image,
    prompt: str,
    model_name: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """
    Request correction from Anthropic Claude Vision.
    
    Requires ANTHROPIC_API_KEY environment variable.
    """
    try:
        import anthropic
    except ImportError:
        print("[vlm-correction] Anthropic library not installed. Install with: pip install anthropic")
        return None, None
    
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("[vlm-correction] ANTHROPIC_API_KEY not set. Skipping VLM correction.")
        return None, None
    
    if model_name is None:
        model_name = "claude-3-opus-20240229"
    
    # Convert image to base64
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
    
    try:
        client = anthropic.Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model_name,
            max_tokens=300,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_base64
                            }
                        },
                        {
                            "type": "text",
                            "text": prompt
                        }
                    ]
                }
            ]
        )
        
        response_text = message.content[0].text
        
        # Parse response
        error_feedback, new_instruction = _parse_vlm_response(response_text)
        
        print(f"[vlm-correction] Anthropic {model_name} response:")
        if error_feedback:
            print(f"  FEEDBACK: {error_feedback}")
        if new_instruction:
            print(f"  INSTRUCTION: {new_instruction}")
        
        return error_feedback, new_instruction
        
    except Exception as e:
        print(f"[vlm-correction] Error requesting Anthropic correction: {e}")
        return None, None


# Global cache for local VLM model (loaded once, reused)
_local_vlm_cache = {
    "model": None,
    "processor": None,
    "model_name": None,
    "device": None,
}


def _request_local_vlm(
    image: Image.Image,
    prompt: str,
    model_name: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Request correction from a local VLM model using transformers.
    Model is cached after first load for efficiency.
    """
    if model_name is None:
        # Default to a small, fast model
        model_name = os.getenv("LOCAL_VLM_MODEL", "llava-hf/llava-1.5-7b-hf")
    
    try:
        from transformers import AutoProcessor, AutoModelForCausalLM
        import torch
    except ImportError:
        print("[vlm-correction] transformers not installed. Install with: pip install transformers torch")
        return None, None
    
    global _local_vlm_cache
    
    try:
        # Load model only if not cached or different model requested
        if (_local_vlm_cache["model"] is None or 
            _local_vlm_cache["model_name"] != model_name):
            
            print(f"[vlm-correction] Loading local VLM model: {model_name}")
            
            # Load processor and model
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            
            # Try to load model on GPU if available, otherwise CPU
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            ).to(device)
            
            # Cache model
            _local_vlm_cache["model"] = model
            _local_vlm_cache["processor"] = processor
            _local_vlm_cache["model_name"] = model_name
            _local_vlm_cache["device"] = device
            
            print(f"[vlm-correction] Model loaded and cached on {device}")
        else:
            print(f"[vlm-correction] Using cached model: {model_name}")
            model = _local_vlm_cache["model"]
            processor = _local_vlm_cache["processor"]
            device = _local_vlm_cache["device"]
        
        # Prepare inputs
        if hasattr(processor, 'apply_chat_template'):
            # For models with chat templates (like LLaVA)
            messages = [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
            ]
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(text=inputs, images=image, return_tensors="pt").to(device)
        else:
            # For simpler models
            inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
        
        # Generate response
        print("[vlm-correction] Generating response...")
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.7,
            )
        
        # Decode response
        generated_text = processor.batch_decode(
            generated_ids[:, inputs['input_ids'].shape[1]:],
            skip_special_tokens=True
        )[0]
        
        print(f"[vlm-correction] Local VLM response received ({len(generated_text)} chars)")
        
        # Parse response
        error_feedback, new_instruction = _parse_vlm_response(generated_text)
        
        if error_feedback:
            print(f"[vlm-correction] FEEDBACK: {error_feedback}")
        if new_instruction:
            print(f"[vlm-correction] INSTRUCTION: {new_instruction}")
        
        return error_feedback, new_instruction
        
    except Exception as e:
        print(f"[vlm-correction] Error with local VLM: {e}")
        print("[vlm-correction] Falling back to rule-based correction...")
        # Fallback: return None to trigger fallback mechanism
        return None, None


def _parse_vlm_response(response_text: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse VLM response to extract feedback and instruction."""
    error_feedback = None
    new_instruction = None
    
    # Try to extract FEEDBACK
    feedback_start = response_text.find("FEEDBACK:")
    if feedback_start != -1:
        feedback_end = response_text.find("\n", feedback_start)
        if feedback_end == -1:
            feedback_end = len(response_text)
        error_feedback = response_text[feedback_start + len("FEEDBACK:"):feedback_end].strip()
    
    # Try to extract INSTRUCTION
    instruction_start = response_text.find("INSTRUCTION:")
    if instruction_start != -1:
        instruction_end = response_text.find("\n", instruction_start)
        if instruction_end == -1:
            instruction_end = len(response_text)
        new_instruction = response_text[instruction_start + len("INSTRUCTION:"):instruction_end].strip()
        # Check if instruction should be kept
        if new_instruction.lower() in ["keep current instruction", "keep current", "no change"]:
            new_instruction = None
    
    return error_feedback, new_instruction


def request_vlm_correction_fallback_manual(
    image: np.ndarray,
    task_description: str,
    info: Dict[str, Any],
    timestep: int,
    manual_reset_count: int = 0,
    vlm_provider: str = "local",  # Default to local (rule-based)
    model_name: Optional[str] = None,
    fallback_to_manual: bool = True,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Request correction from VLM with fallback to manual input if VLM fails.
    
    Args:
        Same as request_vlm_correction, plus:
        fallback_to_manual: If True, fall back to manual input if VLM fails
        
    Returns:
        Tuple of (error_feedback, new_instruction)
    """
    # Try VLM first (local by default - rule-based, always works)
    error_feedback, new_instruction = request_vlm_correction(
        image, task_description, info, timestep, manual_reset_count,
        vlm_provider, model_name
    )
    
    # If VLM failed and fallback is enabled, use manual input
    if fallback_to_manual and (error_feedback is None and new_instruction is None):
        print("\n[vlm-correction] VLM correction returned no feedback. Falling back to manual input...")
        print("\n" + "="*60)
        print("MANUAL CORRECTION (Fallback):")
        print("="*60)
        print("1. FEEDBACK: Brief description of what went wrong")
        print("   (e.g., 'Gripper too far from object', 'Approached from wrong angle')")
        try:
            error_feedback_input = input(
                "\nEnter feedback (optional, press Enter to skip): "
            ).strip()
            if error_feedback_input:
                error_feedback = error_feedback_input
        except EOFError:
            pass
        
        print("\n2. NEW INSTRUCTION: Improved task description")
        print("   (e.g., 'First move left to carrot, then grasp from above')")
        print("   Leave blank to keep current instruction.")
        try:
            new_instruction_input = input(
                "\nEnter new instruction (or press Enter to keep current): "
            ).strip()
            if new_instruction_input:
                new_instruction = new_instruction_input
        except EOFError:
            pass
        print("="*60 + "\n")
    
    return error_feedback, new_instruction

