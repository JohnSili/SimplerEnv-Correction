# Docker Setup for SimplerEnv with OpenVLA

Этот Docker контейнер содержит полную установку SimplerEnv с зависимостями для запуска OpenVLA без reset среды.

## Требования

- Docker (версия 20.10 или выше)
- NVIDIA Docker runtime (для поддержки GPU)
- NVIDIA GPU с CUDA 11.8+
- Минимум 16GB RAM (рекомендуется 32GB)
- Минимум 50GB свободного места на диске

## Быстрый старт

### 1. Сборка образа

```bash
cd docker
./build_and_run.sh
```

Или вручную:

```bash
cd docker
docker build -f Dockerfile.openvla -t simplerenv-openvla:latest ..
```

### 2. Запуск контейнера

#### Вариант A: Используя docker-compose (рекомендуется)

```bash
cd docker
docker-compose -f docker-compose.openvla.yml up -d
docker-compose -f docker-compose.openvla.yml exec simplerenv-openvla bash
```

#### Вариант B: Используя docker run

```bash
docker run --gpus all -it --rm \
  -v $(pwd):/workspace/SimplerEnv-OpenVLA \
  -v $(pwd)/docker/checkpoints:/workspace/SimplerEnv-OpenVLA/checkpoints \
  -v $(pwd)/docker/openvla:/workspace/SimplerEnv-OpenVLA/openvla \
  -v $(pwd)/docker/results:/workspace/SimplerEnv-OpenVLA/results \
  --shm-size=8gb \
  simplerenv-openvla:latest
```

## Использование

После входа в контейнер, вы можете запускать ваши скрипты:

```bash
# Активируйте виртуальное окружение (если нужно)
# source .venv/bin/activate  # не требуется, все установлено глобально

# Запустите тест OpenVLA
python test_openvla_bridge_corrected.py

# Или используйте скрипты
./run_same_config_prompts.sh openvla/openvla-7b ./results_same_config_prompts 0 0
```

## Структура томов

Контейнер монтирует следующие директории:

- `/workspace/SimplerEnv-OpenVLA` - основной проект (read-write)
- `/workspace/SimplerEnv-OpenVLA/checkpoints` - чекпоинты моделей
- `/workspace/SimplerEnv-OpenVLA/openvla` - модели OpenVLA
- `/workspace/SimplerEnv-OpenVLA/results` - результаты экспериментов

## Установленные зависимости

### Системные
- CUDA 11.8 с cuDNN 8
- Python 3.10
- Системные библиотеки для рендеринга (OpenGL, EGL, Mesa)

### Python пакеты
- SimplerEnv и все его зависимости
- ManiSkill2_real2sim
- TensorFlow 2.15.0 с CUDA поддержкой
- PyTorch 2.3.1 с CUDA поддержкой
- Transformers, Flash Attention 2
- Все зависимости из `requirements_full_install.txt`

### OpenVLA специфичные
- torch==2.3.1
- torchvision==0.18.1
- timm==0.9.10
- tokenizers==0.15.2
- accelerate==0.32.1
- flash-attn==2.6.1

## Загрузка моделей OpenVLA

Модели OpenVLA должны быть загружены в директорию `openvla/`:

```bash
# Внутри контейнера или на хосте
cd /workspace/SimplerEnv-OpenVLA
mkdir -p openvla

# Модели будут автоматически загружены при первом использовании через HuggingFace
# Или вы можете загрузить их вручную:
# git clone https://huggingface.co/your-model-path openvla/openvla-7b
```

## Решение проблем

### Проблема: GPU не виден в контейнере

Убедитесь, что:
1. Установлен NVIDIA Docker runtime
2. Используется флаг `--gpus all` или `runtime: nvidia` в docker-compose
3. Проверьте: `nvidia-smi` внутри контейнера

### Проблема: Ошибки Vulkan/рендеринга

Убедитесь, что:
1. Переменная окружения `MUJOCO_GL=egl` установлена
2. Используется EGL рендеринг (установлен по умолчанию)

### Проблема: Недостаточно памяти

Увеличьте `shm_size` в docker-compose или используйте `--shm-size=16gb` в docker run.

### Проблема: Flash Attention не компилируется

Если сборка flash-attn занимает слишком много времени или падает:
- Убедитесь, что в контейнере достаточно памяти
- Проверьте версию CUDA (должна быть 11.8+)
- Можно временно закомментировать flash-attn и использовать стандартный attention

## Остановка контейнера

```bash
# Если использовали docker-compose
docker-compose -f docker-compose.openvla.yml down

# Если использовали docker run
# Просто выйдите из контейнера (Ctrl+D или exit)
```

## Дополнительная информация

- Базовый образ: `nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04`
- Python версия: 3.10
- Рабочая директория: `/workspace/SimplerEnv-OpenVLA`

## Примечания

- Контейнер настроен для работы **без reset среды** (как запрошено)
- Все зависимости установлены глобально, виртуальное окружение не требуется
- Проект монтируется как volume, поэтому изменения в коде видны сразу

