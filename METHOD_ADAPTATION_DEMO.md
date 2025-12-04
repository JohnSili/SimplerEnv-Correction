# Метод адаптации стратегии к ошибкам на основе оценки успешности выполнения действия

## Описание метода

Система адаптирует стратегию VLA к ошибкам через:
1. **Оценку успешности** - анализ текущего состояния задачи через метрики (`info`)
2. **Ожидание корректирующей инструкции** - остановка выполнения и запрос feedback от пользователя
3. **Адаптацию промпта** - включение feedback в промпт для генерации исправленных действий
4. **Продолжение с текущего состояния** - применение исправлений без потери прогресса

---

## Ключевые функции

### 1. Ожидание корректирующей инструкции

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py`

**Строки**: 241-283

```python
# Save intermediate segment video before correction
print(f"[manual-correction] Saving intermediate segment video at step {timestep}...")
segment_video_path = save_episode_outputs(info, segment_suffix=f"{manual_reset_count}")
print(f"[manual-correction] Intermediate segment video saved to: {segment_video_path}")
print("[manual-correction] Please review the video, then press Enter to continue...")
try:
    input()  # ⭐ ОЖИДАНИЕ: Система ждет, пока пользователь просмотрит видео
except EOFError:
    pass

# IMPORTANT: Do NOT reset the environment - continue from current state
# Use the last image (current state) for correction
# This preserves any progress made (e.g., object partially moved)
print(f"[manual-correction] Continuing from current state at step {timestep} (no environment reset).")
print(f"[manual-correction] Using last frame for correction with feedback.")

# Collect feedback for enhanced prompts
error_feedback = None
print("\n" + "="*60)
print("MANUAL CORRECTION:")
print("="*60)
print("1. FEEDBACK: Brief description of what went wrong")
print("   (e.g., 'Gripper too far from object', 'Approached from wrong angle')")
print("   This will be applied to the LAST frame to generate corrected action.")
try:
    error_feedback_input = input(  # ⭐ ОЖИДАНИЕ КОРРЕКТИРУЮЩЕЙ ИНСТРУКЦИИ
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
    new_instruction = input(  # ⭐ ОЖИДАНИЕ НОВОЙ ИНСТРУКЦИИ
        "\nEnter new instruction (or press Enter to keep current): "
    ).strip()
except EOFError:
    new_instruction = ""
print("="*60 + "\n")
if new_instruction:
    task_description = new_instruction
    # Update task description in model without full reset
    if hasattr(model, 'task_description'):
        model.task_description = task_description
```

**Что происходит:**
- Система останавливается на заданном интервале (например, каждые 10 шагов)
- Сохраняет промежуточное видео для анализа
- **Ждет ввода от пользователя** через `input()` - это ключевой момент ожидания корректирующей инструкции
- Пользователь может ввести:
  1. **Feedback** - описание ошибки ("Gripper too far from object")
  2. **Новую инструкцию** - улучшенное описание задачи

---

### 2. Оценка успешности и подготовка контекста

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py`

**Строки**: 171-192

```python
# Prepare context for enhanced prompts (use previous info if available)
context = {
    "info": info if info else {},  # ⭐ ОЦЕНКА УСПЕШНОСТИ: метрики из env.step()
    "timestep": timestep,
    "manual_reset_count": manual_reset_count,
}

# Add error feedback from previous manual reset if available
if hasattr(model, 'prompt_context_history') and model.prompt_context_history:
    last_context_entry = model.prompt_context_history[-1]
    if isinstance(last_context_entry, dict):
        last_context = last_context_entry.get('context', {})
        if isinstance(last_context, dict) and 'error_feedback' in last_context:
            context["error_feedback"] = last_context["error_feedback"]  # ⭐ ИСПОЛЬЗОВАНИЕ ПРЕДЫДУЩЕГО FEEDBACK

if isinstance(agent_obs, dict) and "eef_pos" in agent_obs:
    eef_pos = agent_obs["eef_pos"]
    step_kwargs["eef_pos"] = eef_pos
    context["eef_pos"] = eef_pos

# Add context to step_kwargs for enhanced prompts
step_kwargs["context"] = context  # ⭐ ПЕРЕДАЧА КОНТЕКСТА В МОДЕЛЬ

raw_action, action = model.step(image, task_description, **step_kwargs)
```

**Что происходит:**
- Собирается контекст с метриками успешности (`info`):
  - `is_src_obj_grasped` - объект схвачен?
  - `moved_correct_obj` - правильный объект перемещен?
  - `src_on_target` - объект на цели?
  - `moved_wrong_obj` - перемещен неправильный объект?
- Извлекается предыдущий feedback из истории
- Контекст передается в модель для адаптации промпта

---

### 3. Адаптация промпта на основе feedback

**Файл**: `simpler_env/policies/openvla/openvla_model.py`

**Строки**: 203-263

```python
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
    MAX_PROMPT_LENGTH = 250
    
    parts = []
    error_feedback = context.get('error_feedback')  # ⭐ ИЗВЛЕЧЕНИЕ FEEDBACK
    manual_reset_count = context.get('manual_reset_count', 0)
    info = context.get('info', {})  # ⭐ ИСПОЛЬЗОВАНИЕ МЕТРИК УСПЕШНОСТИ
    timestep = context.get('timestep', 0)
    
    # Always include base task (highest priority)
    parts.append(base_task)
    
    # Add error feedback if available (second highest priority)
    if error_feedback:  # ⭐ АДАПТАЦИЯ: добавление feedback в промпт
        # Truncate feedback if too long
        feedback_text = error_feedback[:100] if len(error_feedback) > 100 else error_feedback
        parts.append(f"\nFEEDBACK: {feedback_text}")
    
    # Add only most critical status info (if space allows)
    if isinstance(info, dict):
        # ⭐ АДАПТАЦИЯ НА ОСНОВЕ ОЦЕНКИ УСПЕШНОСТИ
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
    
    return enhanced_prompt
```

**Что происходит:**
- Промпт адаптируется на основе:
  1. **Feedback от пользователя** - добавляется как "FEEDBACK: ..."
  2. **Метрик успешности** - автоматически добавляются статусы на основе `info`
  3. **Счетчика попыток** - учитывается количество неудачных попыток
- Промпт оптимизируется по длине (максимум 250 символов)

---

### 4. Применение исправленного действия

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py`

**Строки**: 294-324

```python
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
raw_action_corrected, action_corrected = model.step(  # ⭐ ГЕНЕРАЦИЯ ИСПРАВЛЕННОГО ДЕЙСТВИЯ
    image, task_description, **step_kwargs_correction
)
predicted_actions.append(raw_action_corrected)
predicted_terminated = bool(action_corrected["terminate_episode"][0] > 0)

# Execute the corrected action
obs, reward, done, truncated, info = env.step(  # ⭐ ВЫПОЛНЕНИЕ ИСПРАВЛЕННОГО ДЕЙСТВИЯ
    np.concatenate(
        [action_corrected["world_vector"], action_corrected["rot_axangle"], action_corrected["gripper"]]
    ),
)
```

**Что происходит:**
- Feedback сохраняется в истории для использования на следующих шагах
- **Исправленное действие генерируется сразу** для текущего кадра (без reset среды)
- Действие выполняется, и цикл продолжается с новым наблюдением

---

## Полный цикл адаптации

```
1. Выполнение действий (шаги 0-9)
   ↓
2. Оценка успешности (info: is_src_obj_grasped=False, moved_correct_obj=False)
   ↓
3. Остановка на шаге 10 (manual_reset_interval=10)
   ↓
4. Сохранение видео для анализа
   ↓
5. ⭐ ОЖИДАНИЕ КОРРЕКТИРУЮЩЕЙ ИНСТРУКЦИИ (input())
   ↓
6. Пользователь вводит: "Gripper too far from object"
   ↓
7. Адаптация промпта: "put carrot on plate\nFEEDBACK: Gripper too far from object"
   ↓
8. Генерация исправленного действия для текущего кадра
   ↓
9. Выполнение исправленного действия
   ↓
10. Продолжение выполнения с адаптированной стратегией
```

---

## Ключевые файлы для демонстрации

1. **`simpler_env/evaluation/maniskill2_evaluator.py`** (строки 241-324)
   - Ожидание корректирующей инструкции
   - Применение feedback

2. **`simpler_env/policies/openvla/openvla_model.py`** (строки 118-138, 203-263)
   - Адаптация промпта
   - Формирование enhanced prompt

3. **`simpler_env/evaluation/maniskill2_evaluator.py`** (строки 171-194)
   - Оценка успешности
   - Подготовка контекста

---

## Пример использования

```bash
# Запуск с manual correction каждые 10 шагов
cd /root/workspace/SimplerEnv-OpenVLA
bash run_single_episode.sh 0 60 10 6
```

На шаге 10 система остановится и будет ждать:
1. Просмотра видео (Enter)
2. Ввода feedback ("Gripper too far from object")
3. Ввода новой инструкции (опционально)

Затем система адаптирует промпт и продолжит выполнение с исправленными действиями.


