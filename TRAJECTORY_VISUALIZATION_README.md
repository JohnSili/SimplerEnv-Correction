# Визуализация траекторий для анализа влияния промптов на стратегию VLA

Этот набор инструментов позволяет визуализировать, как разные промпты влияют на стратегию движения VLA через анализ траекторий действий.

## Что было сделано

1. **Исправлена ошибка** с переменной `os` в evaluator
2. **Добавлено сохранение действий** в JSON формат для последующего анализа
3. **Создан скрипт визуализации** траекторий (`visualize_prompt_trajectories.py`)
4. **Создан скрипт для видео с траекториями** (`create_trajectory_overlay_video.py`)

## Использование

### 1. Запуск тестирования (если еще не запущено)

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

./run_same_config_prompts.sh openvla/openvla-7b ./results_same_config_prompts 0 0
```

**Важно:** После этого запуска будут сохранены:
- Видео с текстовыми оверлеями (инструкции и фидбеки)
- JSON файлы с действиями (`*_actions.json`) для каждого видео

### 2. Создание графиков сравнения траекторий

**Вариант A: Используя скрипт (рекомендуется):**
```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
./visualize_trajectories.sh ./results_same_config_prompts ./trajectory_visualizations
```

**Вариант B: Прямой запуск:**
```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
python visualize_prompt_trajectories.py \
    --results-dir ./results_same_config_prompts \
    --output-dir ./trajectory_visualizations
```

Это создаст:
- `trajectory_comparison.png` - графики сравнения:
  - Success rate по промптам
  - Длина фидбека vs успех
  - Категории промптов
  - **Траектории действий (world_vector)** - показывает реальные траектории движения

### 3. Создание видео с наложенными траекториями

**Вариант A: Используя скрипт (рекомендуется):**
```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
./create_trajectory_videos.sh ./results_same_config_prompts ./trajectory_videos
```

**Вариант B: Прямой запуск:**
```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
python create_trajectory_overlay_video.py \
    --results-dir ./results_same_config_prompts \
    --output-dir ./trajectory_videos
```

Это создаст для каждого промпта видео с:
- **Наложенной траекторией движения** (зеленая линия показывает путь)
- **Текущей позицией** (красная точка)
- **Информацией о промпте и фидбеке** на каждом кадре
- **Координатами текущей позиции** (X, Y)

### 4. Создание side-by-side сравнения видео

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
python visualize_prompt_trajectories.py \
    --results-dir ./results_same_config_prompts \
    --output-dir ./trajectory_visualizations \
    --create-comparison-video \
    --selected-prompts baseline_no_feedback spatial_left spatial_right
```

Это создаст одно видео, где несколько промптов показаны рядом для прямого сравнения.

## Что показывают визуализации

### График траекторий (trajectory_comparison.png)

- **Траектории действий** - показывает, как разные промпты влияют на путь движения робота
- Круг = начальная позиция
- Квадрат = конечная позиция
- Цветные линии = траектории для разных промптов

### Видео с траекториями

- **Зеленая линия** = путь движения робота (world_vector)
- **Красная точка** = текущая позиция
- **Текст** = информация о промпте, фидбеке и координатах

## Интерпретация результатов

1. **Разные траектории** = промпт влияет на стратегию движения
2. **Похожие траектории** = промпт не сильно влияет на стратегию
3. **Более прямые траектории** = более эффективная стратегия
4. **Извилистые траектории** = менее эффективная или неопределенная стратегия

## Структура файлов

После запуска тестирования:

```
results_same_config_prompts/
├── final_results.json
├── test_config.json
├── bridge_table_1_v1/.../
│   └── *prompt_<name>*/
│       ├── *.mp4                    # Видео с текстовыми оверлеями
│       ├── *_actions.json           # Действия для визуализации
│       └── actions/
│           └── *.png                 # Визуализация действий
└── trajectory_videos/                # После create_trajectory_overlay_video.py
    └── <prompt_name>_trajectory.mp4  # Видео с наложенными траекториями
```

## Примеры использования

### Сравнить только несколько промптов:

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate
python create_trajectory_overlay_video.py \
    --results-dir ./results_same_config_prompts \
    --selected-prompts baseline_no_feedback spatial_left detailed_step_by_step
```

### Создать все визуализации:

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

# 1. Графики
./visualize_trajectories.sh ./results_same_config_prompts

# 2. Видео с траекториями
./create_trajectory_videos.sh ./results_same_config_prompts

# 3. Side-by-side сравнение
python visualize_prompt_trajectories.py \
    --results-dir ./results_same_config_prompts \
    --create-comparison-video
```

## Требования

- `opencv-python` (cv2)
- `matplotlib`
- `numpy`
- `PIL` (Pillow)

Все должно быть установлено в `.venv`.

