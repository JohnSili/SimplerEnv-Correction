# Оптимизация длины промпта

## Проблема
Входной промпт может стать слишком длинным после добавления:
- Feedback от пользователя
- Статусной информации (grasped, moved, etc.)
- Информации о попытках
- Рекомендаций по таймстепам

Длинные промпты могут:
- Превысить лимиты токенов модели
- Ухудшить качество предсказаний
- Замедлить обработку

## Решение

### 1. Уменьшен лимит промпта
- **Было**: 500 символов
- **Стало**: 250 символов (консервативный лимит)

### 2. Приоритизация информации
Порядок приоритетов:
1. **Base task** (всегда включен)
2. **Error feedback** (если есть)
3. **Критический статус** (только самое важное)
4. **Счетчик попыток** (только если > 1)

### 3. Обрезка длинного feedback
- Feedback обрезается до 100 символов при добавлении
- Если промпт все еще слишком длинный, feedback обрезается до 80 символов

### 4. Упрощенные сообщения
- Убраны длинные фразы типа "Based on this feedback, adjust your approach accordingly"
- Используются короткие статусы: "STATUS: Object grasped. Move to target."

### 5. Ограничение истории
- История промптов ограничена последними 3 записями
- Предотвращает накопление информации

### 6. Логирование
- Выводится длина промпта при каждом шаге
- Предупреждение, если промпт > 200 символов

## Примеры

### До оптимизации:
```
put the carrot on the plate

IMPORTANT FEEDBACK: Gripper too far from object
Based on this feedback, adjust your approach accordingly.

This is attempt #2. Previous attempts were not fully successful. Try a different strategy.

CURRENT STATUS: The object has NOT been grasped yet.
ACTION NEEDED: Move closer to the object and ensure the gripper is properly positioned before closing.

PROGRESS UPDATE: You have been working on this task for a while.
RECOMMENDATION: Be patient, slow down your movements, and focus on precision.
```
**Длина**: ~350 символов

### После оптимизации:
```
put the carrot on the plate
FEEDBACK: Gripper too far from object
STATUS: Not grasped. Move closer.
Attempt #2.
```
**Длина**: ~100 символов

## Результат
- Промпты стали короче и фокусированнее
- Важная информация (feedback) сохраняется
- Меньше риск превышения лимитов токенов
- Лучшая производительность модели

