# Ключевые фрагменты кода для демонстрации

## 1. Ожидание корректирующей инструкции

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py:266-270`

```python
error_feedback_input = input(
    "\nEnter feedback (optional, press Enter to skip): "
).strip()
if error_feedback_input:
    error_feedback = error_feedback_input
```

**Что делает**: Система останавливается и ждет ввода feedback от пользователя.

---

## 2. Оценка успешности выполнения

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py:172-176`

```python
context = {
    "info": info if info else {},  # Метрики успешности из env.step()
    "timestep": timestep,
    "manual_reset_count": manual_reset_count,
}
```

**Метрики в `info`**:
- `is_src_obj_grasped` - объект схвачен?
- `moved_correct_obj` - правильный объект перемещен?
- `src_on_target` - объект на цели?
- `moved_wrong_obj` - перемещен неправильный объект?

---

## 3. Адаптация промпта на основе feedback

**Файл**: `simpler_env/policies/openvla/openvla_model.py:229-233`

```python
# Add error feedback if available (second highest priority)
if error_feedback:
    # Truncate feedback if too long
    feedback_text = error_feedback[:100] if len(error_feedback) > 100 else error_feedback
    parts.append(f"\nFEEDBACK: {feedback_text}")
```

**Результат**: Промпт становится:
```
put the carrot on the plate
FEEDBACK: Gripper too far from object
```

---

## 4. Адаптация на основе оценки успешности

**Файл**: `simpler_env/policies/openvla/openvla_model.py:236-242`

```python
# Add only most critical status info (if space allows)
if isinstance(info, dict):
    if info.get('moved_wrong_obj') is True:
        parts.append("\nWARNING: Wrong object! Release and find correct one.")
    elif info.get('moved_correct_obj') is True and info.get('src_on_target') is False:
        parts.append("\nSTATUS: Object grasped. Move to target.")
    elif info.get('is_src_obj_grasped') is False and manual_reset_count == 0:
        parts.append("\nSTATUS: Not grasped. Move closer.")
```

**Результат**: Автоматическое добавление статусов на основе метрик.

---

## 5. Применение исправленного действия

**Файл**: `simpler_env/evaluation/maniskill2_evaluator.py:321-324`

```python
# Generate corrected action using last image with feedback
raw_action_corrected, action_corrected = model.step(
    image, task_description, **step_kwargs_correction
)
```

**Что делает**: Генерирует исправленное действие для текущего кадра с учетом feedback.

---

## Полный пример потока

```python
# Шаг 1: Оценка успешности
obs, reward, done, truncated, info = env.step(action)
# info = {'is_src_obj_grasped': False, 'moved_correct_obj': False}

# Шаг 2: Остановка и ожидание корректирующей инструкции
if timestep % manual_reset_interval == 0:
    error_feedback = input("Enter feedback: ")  # "Gripper too far"
    
# Шаг 3: Адаптация промпта
context = {
    "info": info,
    "error_feedback": error_feedback
}
enhanced_prompt = _format_enhanced_prompt(task, context)
# Результат: "put carrot on plate\nFEEDBACK: Gripper too far"

# Шаг 4: Генерация исправленного действия
corrected_action = model.step(image, enhanced_prompt, context=context)

# Шаг 5: Выполнение исправленного действия
env.step(corrected_action)
```


