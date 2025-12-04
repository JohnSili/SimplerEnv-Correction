# Быстрый старт - Docker контейнер для SimplerEnv + OpenVLA

## Шаг 1: Сборка образа

```bash
cd /root/workspace/SimplerEnv-OpenVLA/docker
./build_and_run.sh
```

Или вручную:
```bash
cd /root/workspace/SimplerEnv-OpenVLA
docker build -f docker/Dockerfile.openvla -t simplerenv-openvla:latest .
```

## Шаг 2: Запуск контейнера

### Вариант 1: Docker Compose (рекомендуется)

```bash
cd /root/workspace/SimplerEnv-OpenVLA/docker
docker-compose -f docker-compose.openvla.yml up -d
docker-compose -f docker-compose.openvla.yml exec simplerenv-openvla bash
```

### Вариант 2: Docker Run

```bash
docker run --gpus all -it --rm \
  -v /root/workspace/SimplerEnv-OpenVLA:/workspace/SimplerEnv-OpenVLA \
  --shm-size=8gb \
  simplerenv-openvla:latest
```

## Шаг 3: Использование внутри контейнера

```bash
# Перейдите в директорию проекта
cd /workspace/SimplerEnv-OpenVLA

# Запустите ваш скрипт
python test_openvla_bridge_corrected.py

# Или используйте bash скрипты
./run_same_config_prompts.sh openvla/openvla-7b ./results_same_config_prompts 0 0
```

## Важные замечания

1. **GPU поддержка**: Убедитесь, что у вас установлен NVIDIA Docker runtime
2. **Модели OpenVLA**: Модели будут автоматически загружены при первом запуске через HuggingFace
3. **Результаты**: Сохраняются в директории `results/` которая монтируется как volume
4. **Без reset**: Контейнер настроен для работы без сброса окружения Python

## Остановка

```bash
# Если использовали docker-compose
docker-compose -f docker-compose.openvla.yml down

# Если использовали docker run
exit  # или Ctrl+D
```

## Проверка установки

Внутри контейнера выполните:

```bash
python -c "import simpler_env; print('SimplerEnv OK')"
python -c "import torch; print(f'PyTorch {torch.__version__} OK')"
python -c "from transformers import AutoModelForVision2Seq; print('Transformers OK')"
nvidia-smi  # Проверка GPU
```

## Решение проблем

- **GPU не виден**: Проверьте `nvidia-smi` и убедитесь, что используется `--gpus all`
- **Недостаточно памяти**: Увеличьте `--shm-size=16gb` или больше
- **Flash Attention не компилируется**: Это нормально, может занять 10-20 минут при первой сборке

