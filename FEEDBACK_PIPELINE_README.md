# Пайплайн для тестирования фидбеков

Этот пайплайн позволяет автоматически тестировать разные варианты промптов-фидбеков и визуализировать их влияние на поведение робота.

## Основные возможности

1. **Автоматическое тестирование разных фидбеков** - запуск множества эпизодов с разными вариантами фидбека
2. **Визуализация на видео** - на каждом кадре видео отображается:
   - Текущая инструкция
   - Активный фидбек (если есть)
   - История изменений инструкций и фидбеков
3. **Анализ результатов** - сравнение эффективности разных фидбеков

## Использование

### 1. Тестирование разных промптов на ОДНОЙ конфигурации среды

**Это самый точный способ сравнения**, так как все параметры среды (позиция робота, позиция объекта) остаются идентичными, меняются только промпты-фидбеки.

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

# Быстрый запуск
./run_same_config_prompts.sh openvla/openvla-7b ./results_same_config_prompts 0 0

# Или с полными параметрами
python test_same_config_different_prompts.py \
    --ckpt-path openvla/openvla-7b \
    --logging-dir ./results_same_config_prompts \
    --gpu-id 0 \
    --obj-episode-id 0 \
    --robot-init-x 0.147 \
    --robot-init-y 0.028 \
    --manual-reset-interval 20 \
    --manual-reset-limit 2
```

**Важно:** Параметр `--obj-episode-id` должен быть одинаковым для всех тестов - это гарантирует идентичную конфигурацию среды (одинаковое начальное положение объекта).

### 2. Запуск тестирования разных фидбеков (разные конфигурации)

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

python test_feedback_pipeline.py \
    --ckpt-path openvla/openvla-7b \
    --logging-dir ./results_feedback_test \
    --gpu-id 0 \
    --obj-episode-end 5 \
    --manual-reset-interval 20 \
    --manual-reset-limit 2
```

### 2. Анализ результатов

```bash
python analyze_feedback_results.py \
    --results-dir ./results_feedback_test
```

Это создаст:
- `feedback_comparison.png` - график сравнения всех вариантов фидбека
- `feedback_improvements.png` - график улучшений относительно baseline
- `analysis.json` - детальный анализ в JSON формате

### 3. Запуск с автоматическим фидбеком (без интерактивного ввода)

```bash
cd /root/workspace/SimplerEnv-OpenVLA
source .venv/bin/activate

# Создаем JSON файл с фидбеком
echo '{"default": "carrot is on the left side, move closer to the left side"}' > feedback.json

# Запускаем с автоматическим фидбеком
CUDA_VISIBLE_DEVICES=0 python simpler_env/main_inference.py \
    --policy-model openvla \
    --ckpt-path openvla/openvla-7b \
    --action-ensemble-temp -0.8 \
    --logging-dir ./results_auto_feedback \
    --robot widowx \
    --policy-setup widowx_bridge \
    --control-freq 5 \
    --sim-freq 500 \
    --max-episode-steps 120 \
    --env-name PutCarrotOnPlateInScene-v0 \
    --scene-name bridge_table_1_v1 \
    --rgb-overlay-path ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png \
    --robot-init-x 0.147 0.147 1 \
    --robot-init-y 0.028 0.028 1 \
    --obj-variation-mode episode \
    --obj-episode-range 0 5 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    --manual-reset-interval 20 \
    --manual-reset-limit 2 \
    --auto-feedback feedback.json
```

## Варианты промптов-фидбеков

### В `test_same_config_different_prompts.py` (для одинаковой конфигурации):

- `baseline_no_feedback` - baseline без фидбека
- `spatial_left` - "carrot is on the left side, move closer to the left side"
- `spatial_right` - "carrot is on the right side, move closer to the right side"
- `distance` - "move closer to the carrot before grasping"
- `angle` - "approach the carrot from above at a better angle"
- `gripper` - "open gripper wider and position it above the carrot"
- `detailed_step_by_step` - подробный пошаговый фидбек
- `minimal` - минималистичный фидбек "left side"
- `action_sequence` - "first move left, then approach from above, then grasp"
- `correction_focused` - "you are too far right, move left towards the carrot"
- `goal_oriented` - "focus on reaching the carrot on the left side of the plate"
- `precision` - "move slowly and precisely towards the carrot on the left"

### В `test_feedback_pipeline.py` (для разных конфигураций):

- `no_feedback` - baseline без фидбека
- `spatial_left` - "carrot is on the left side, move closer to the left side"
- `spatial_right` - "carrot is on the right side, move closer to the right side"
- `distance` - "move closer to the carrot before grasping"
- `angle` - "approach the carrot from above at a better angle"
- `gripper` - "open gripper wider and position it above the carrot"
- `detailed` - подробный фидбек с пошаговыми инструкциями
- `minimal` - минималистичный фидбек "left side"
- `action_oriented` - фидбек, ориентированный на действия

## Формат JSON для фидбека

Можно создать JSON файл с разными фидбеками для разных шагов:

```json
{
  "default": "general feedback text",
  "reset_1": "feedback for first reset",
  "reset_2": "feedback for second reset",
  "step_20": "feedback at step 20",
  "step_40": "feedback at step 40"
}
```

## Визуализация на видео

На каждом кадре видео теперь отображается:

1. **Step: X** - номер шага
2. **Instruction:** - текущая инструкция (разбита на строки, если длинная)
3. **Feedback:** - активный фидбек (если есть)
4. **History:** - последние 3 изменения инструкций/фидбеков с указанием шага

Текст отображается в левом верхнем углу с полупрозрачным черным фоном для лучшей читаемости.

## Результаты

После запуска тестирования в директории результатов будут:

### Для `test_same_config_different_prompts.py`:
- `test_config.json` - конфигурация теста (одинаковая для всех промптов)
- `results.json` - промежуточные результаты
- `final_results.json` - финальные результаты всех тестов с анализом
- Видео с текстовыми оверлеями для каждого варианта промпта
- Все тесты используют **одинаковую конфигурацию среды** (один и тот же `obj_episode_id`)

### Для `test_feedback_pipeline.py`:
- `results.json` - промежуточные результаты
- `final_results.json` - финальные результаты всех тестов
- Видео с текстовыми оверлеями для каждого варианта фидбека

### После анализа (`analyze_feedback_results.py`):
- `analysis.json` - детальный анализ
- `feedback_comparison.png` - график сравнения
- `feedback_improvements.png` - график улучшений

## Сравнение подходов

1. **`test_same_config_different_prompts.py`** - для точного сравнения влияния промптов:
   - ✅ Одинаковая конфигурация среды (идентичные начальные условия)
   - ✅ Прямое сравнение эффективности разных промптов
   - ✅ Идеально для A/B тестирования промптов

2. **`test_feedback_pipeline.py`** - для тестирования на множестве конфигураций:
   - ✅ Разные конфигурации среды (больше разнообразия)
   - ✅ Статистическая значимость результатов
   - ✅ Идеально для оценки общей эффективности фидбеков

