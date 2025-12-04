# Возможности корректировки OpenVLA в Simpler

## Текущее состояние

После анализа кода `simpler_env/policies/openvla/openvla_model.py` и его использования:

### Что уже доступно для корректировки:

1. **`action_scale`** (текущий масштаб: 1.0)
   - Масштабирует все действия (translation + rotation)
   - Можно уменьшить для более точных движений (например, 0.5)
   - Можно увеличить для более быстрых движений (например, 1.5)
   - **Где менять**: параметр `--action-scale` в `main_inference.py`

2. **`task_description`** (инструкция)
   - Можно менять текст инструкции вручную при manual reset
   - Модель получает текст через `processor(prompt, image)`
   - Можно использовать более детальные или другие формулировки
   - **Примеры корректировки**:
     - "pick up the carrot" → "gently grasp the carrot from the top"
     - "place on plate" → "carefully place the carrot on the center of the plate"

3. **`image_size`** (текущий размер: [224, 224])
   - Размер входного изображения для модели
   - Больше = больше деталей, но медленнее
   - Меньше = быстрее, но меньше деталей
   - **Проблема**: жестко задано в `__init__`, нет параметра

### Что НЕ доступно в OpenVLA (но есть в других моделях):

1. **Action Ensemble** (есть в SpatialVLA, OpenPi, Pi0)
   - Сглаживание действий по истории предсказаний
   - Использует `ActionEnsembler` с температурой для взвешивания
   - OpenVLA делает `do_sample=False` - детерминированное предсказание

2. **Sampling/Temperature** (есть в некоторых моделях)
   - OpenVLA всегда использует `do_sample=False`
   - Нет возможности добавить стохастичность или разнообразие

3. **Image History** (есть в SpatialVLA)
   - SpatialVLA использует историю изображений (`image_history`)
   - OpenVLA работает только с текущим изображением

## Рекомендации для корректировки

### ✅ Вариант 1: Улучшенные промпты с контекстом (РЕАЛИЗОВАНО)
После просмотра видео и понимания проблемы:
- **Автоматическое добавление контекста**: Система автоматически добавляет информацию о:
  - Состоянии выполнения задачи (успехи/неудачи по метрикам)
  - Номере попытки при manual reset
  - Отзыве о том, что пошло не так (можно указать вручную)
  - Текущем шаге эпизода
  
- **Целевая обратная связь**:
  - Если объект не захвачен → "Focus on achieving a firm grasp of the object."
  - Если объект захвачен, но не размещён → "You successfully grasped the object. Now carefully place it on the target location."
  - Если перемещён неправильный объект → "Important: Make sure you are manipulating the correct object."
  - Если много шагов прошло → "You are making progress. Continue carefully."

- **Ручной ввод feedback**: При manual reset можно указать, что именно пошло не так:
  ```
  Enter feedback about what went wrong (optional, press Enter to skip): 
  The gripper missed the carrot by 2cm, need to approach from above
  ```

**Реализация**: ✅ Полностью реализовано в `openvla_model.py` и `maniskill2_evaluator.py`

### Вариант 2: Модификация инструкции (улучшено)
После просмотра видео и понимания проблемы:
- Изменить формулировку задачи
- Добавить детали (например, "slowly", "carefully", "from above")
- Разбить на подзадачи

**Реализация**: Можно менять `task_description` при manual reset, теперь работает в комбинации с улучшенными промптами

### Вариант 2: Динамическое изменение `action_scale`
В зависимости от ситуации можно:
- Уменьшить масштаб для точных операций (захват, размещение)
- Увеличить для быстрых перемещений

**Требует**: Модификация кода для динамического изменения `action_scale`

### Вариант 3: Добавить Action Ensemble в OpenVLA
Использовать подход из SpatialVLA:
- Добавить `ActionEnsembler` в `OpenVLAInference`
- Сглаживать действия по истории предсказаний
- Использовать температуру для контроля сглаживания

**Требует**: Модификация `openvla_model.py`

### Вариант 4: Добавить поддержку Image History
Использовать историю изображений как в SpatialVLA:
- Сохранять последние N изображений
- Передавать историю в модель (если модель поддерживает)

**Требует**: 
- Модификация `openvla_model.py`
- Проверка, поддерживает ли модель OpenVLA историю изображений

### Вариант 5: Fine-tuning промпта с контекстом
Добавить в промпт информацию о предыдущих действиях или состоянии:
- "I tried to pick up the carrot but missed. Now I will try again more carefully."
- "The carrot is near the edge. I need to approach from the side."

**Требует**: Модификация логики формирования промпта

## Использование улучшенных промптов

### Автоматическая работа
Улучшенные промпты работают автоматически при наличии контекста:
- Информация о метриках успеха добавляется в каждый шаг
- При manual reset система учитывает номер попытки
- Контекст передаётся через параметр `context` в `model.step()`

### Ручная корректировка при manual reset
1. **Просмотр видео**: После manual reset сохраняется промежуточное видео
2. **Ввод feedback**: 
   ```
   Enter feedback about what went wrong (optional, press Enter to skip): 
   ```
   Можете описать проблему на английском или русском (система передаст в промпт как есть)
   
3. **Новая инструкция**:
   ```
   Enter new instruction (leave blank to keep current): 
   ```
   Можете изменить задачу или оставить текущую

### Примеры feedback
- `"The gripper was too far from the object, need to approach more carefully"`
- `"Missed the grasp, need to slow down"`
- `"Placed in wrong location, need to aim for the center of the plate"`
- `"Object fell during movement, need firmer grasp"`

### Отладочный вывод
Когда промпт улучшается, выводится:
```
[enhanced-prompt] Original: put the carrot on the plate
[enhanced-prompt] Enhanced: put the carrot on the plate
Note: The gripper was too far from the object, need to approach more carefully
This is attempt #2. Previous attempts were not fully successful.
Focus on achieving a firm grasp of the object.
```

## Следующие шаги

1. ✅ **Улучшенные промпты**: Реализовано и готово к тестированию

2. **Тестирование с изменением `action_scale`**:
   ```bash
   # Меньший масштаб для точности
   --action-scale 0.5
   
   # Больший масштаб для скорости
   --action-scale 1.5
   ```

3. **Эксперименты с формулировками инструкций**:
   - Тестировать разные формулировки при manual reset
   - Собирать статистику успешности
   - Комбинировать с автоматическим feedback

4. **Добавление Action Ensemble** (если нужно):
   - Изучить влияние на поведение
   - Добавить параметр `action_ensemble_temp` в OpenVLA

5. **Анализ логов действий**:
   - Смотреть на визуализации действий (`actions/*.png`)
   - Определять паттерны ошибок
   - Использовать для улучшения feedback при manual reset

## Код для модификации

### Основной файл для изменений:
- `simpler_env/policies/openvla/openvla_model.py` - класс `OpenVLAInference`

### Ключевые методы:
- `__init__()` - инициализация параметров
- `step()` - предсказание действия (строка 72-145)
- `reset()` - сброс состояния

### Полезные файлы для изучения:
- `simpler_env/policies/spatialvla/spatialvla_model.py` - пример с Action Ensemble
- `simpler_env/utils/action/action_ensemble.py` - реализация ActionEnsembler

