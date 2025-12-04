from collections import defaultdict
import os
from pathlib import Path
from typing import List, Tuple

from matplotlib import pyplot as plt
import mediapy as media
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation

FONT_PATH = str(Path(__file__) / "fonts/UbuntuMono-R.ttf")

_rng = np.random.RandomState(0)
_palette = ((_rng.random((3 * 255)) * 0.7 + 0.3) * 255).astype(np.uint8).tolist()
_palette = [0, 0, 0] + _palette


def add_text_to_image(image, text_lines, position=(10, 10), font_size=20, bg_color=(0, 0, 0, 180)):
    """
    Добавляет текст на изображение с полупрозрачным фоном.
    
    Args:
        image: numpy array (H, W, 3) uint8
        text_lines: list of strings to display
        position: (x, y) position for text
        font_size: font size
        bg_color: (R, G, B, alpha) background color
    
    Returns:
        numpy array with text overlay
    """
    pil_image = Image.fromarray(image)
    draw = ImageDraw.Draw(pil_image, 'RGBA')
    
    # Пытаемся загрузить шрифт
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except:
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except:
            font = ImageFont.load_default()
    
    # Вычисляем размеры текста
    line_height = font_size + 5
    max_width = 0
    for line in text_lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        max_width = max(max_width, bbox[2] - bbox[0])
    
    # Рисуем полупрозрачный фон
    bg_rect = [
        position[0] - 5,
        position[1] - 5,
        position[0] + max_width + 10,
        position[1] + len(text_lines) * line_height + 5
    ]
    draw.rectangle(bg_rect, fill=bg_color)
    
    # Рисуем текст
    y_offset = position[1]
    for i, line in enumerate(text_lines):
        draw.text((position[0], y_offset), line, fill=(255, 255, 255, 255), font=font)
        y_offset += line_height
    
    return np.array(pil_image.convert('RGB'))


def write_video(path, images, fps=5, text_overlay=None):
    """
    Сохраняет видео из списка изображений.
    
    Args:
        path: путь для сохранения видео
        images: list of numpy arrays (H, W, 3) uint8
        fps: frames per second
        text_overlay: optional dict with keys:
            - 'texts': list of lists of strings, one per frame
            - 'position': (x, y) position for text
            - 'font_size': font size
    """
    # images: list of numpy arrays
    root_dir = Path(path).parent
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    if not isinstance(images[0], np.ndarray):
        images_npy = [image.numpy() for image in images]
    else:
        images_npy = images
    
    # Добавляем текст на кадры, если указано
    if text_overlay is not None:
        texts = text_overlay.get('texts', [])
        position = text_overlay.get('position', (10, 10))
        font_size = text_overlay.get('font_size', 20)
        
        images_with_text = []
        for i, image in enumerate(images_npy):
            if i < len(texts) and texts[i]:
                image_with_text = add_text_to_image(image, texts[i], position, font_size)
                images_with_text.append(image_with_text)
            else:
                images_with_text.append(image)
        images_npy = images_with_text
    
    media.write_video(path, images_npy, fps=fps)

def write_interval_video(path, images, fps=5, interval=20):
    # images: list of numpy arrays
    root_dir = Path(path).parent
    if not os.path.exists(root_dir):
        os.makedirs(root_dir)
    print(f"skip writting video D:")
    os.system(f"touch {path}")
    return

    if not isinstance(images[0], np.ndarray):
        images_npy = [image.numpy() for image in images]
    else:
        images_npy = images
    media.write_video(path, images_npy[::interval], fps=fps)

def plot_pred_and_gt_action_trajectory(predicted_actions, gt_actions, stacked_images):
    """
    Plot predicted and ground truth action trajectory
    Args:
        predicted_actions: list of dict with keys as ['terminate_episode', 'world_vector', 'rotation_delta', 'gripper_closedness_action']
        gt_actions: list of dict with keys as ['terminate_episode', 'world_vector', 'rotation_delta', 'gripper_closedness_action']
        stacked_images: np.array, [H, W * n_images, 3], uint8 (here n_images does not need to be the same as the length of predicted_actions or gt_actions)
    """

    action_name_to_values_over_time = defaultdict(list)
    predicted_action_name_to_values_over_time = defaultdict(list)
    figure_layout = [
        "terminate_episode_0",
        "terminate_episode_1",
        "terminate_episode_2",
        "world_vector_0",
        "world_vector_1",
        "world_vector_2",
        "rotation_delta_0",
        "rotation_delta_1",
        "rotation_delta_2",
        "gripper_closedness_action_0",
    ]
    action_order = [
        "terminate_episode",
        "world_vector",
        "rotation_delta",
        "gripper_closedness_action",
    ]

    for i, action in enumerate(gt_actions):
        for action_name in action_order:
            for action_sub_dimension in range(action[action_name].shape[0]):
                # print(action_name, action_sub_dimension)
                title = f"{action_name}_{action_sub_dimension}"
                action_name_to_values_over_time[title].append(action[action_name][action_sub_dimension])
                predicted_action_name_to_values_over_time[title].append(
                    predicted_actions[i][action_name][action_sub_dimension]
                )

    figure_layout = [["image"] * len(figure_layout), figure_layout]

    plt.rcParams.update({"font.size": 12})

    fig, axs = plt.subplot_mosaic(figure_layout)
    fig.set_size_inches([45, 10])

    for i, (k, v) in enumerate(action_name_to_values_over_time.items()):

        axs[k].plot(v, label="ground truth")
        axs[k].plot(predicted_action_name_to_values_over_time[k], label="predicted action")
        axs[k].set_title(k)
        axs[k].set_xlabel("Time in one episode")

    axs["image"].imshow(stacked_images)
    axs["image"].set_xlabel("Time in one episode (subsampled)")

    plt.legend()
    plt.show()
