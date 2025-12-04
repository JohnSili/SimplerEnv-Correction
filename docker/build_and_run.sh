#!/bin/bash
# Script to build and run SimplerEnv-OpenVLA Docker container

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "=========================================="
echo "SimplerEnv-OpenVLA Docker Setup"
echo "=========================================="
echo "Project root: $PROJECT_ROOT"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if nvidia-docker is available (for GPU support)
if ! command -v nvidia-docker &> /dev/null && ! docker info | grep -q nvidia; then
    echo "Warning: nvidia-docker might not be configured. GPU support may not work."
    echo "Make sure you have NVIDIA Docker runtime installed."
fi

# Build the Docker image
echo "Building Docker image..."
cd "$SCRIPT_DIR"
docker build -f Dockerfile.openvla -t simplerenv-openvla:latest "$PROJECT_ROOT"

if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Docker image built successfully!"
    echo ""
    echo "To run the container, use one of the following:"
    echo ""
    echo "1. Using docker-compose:"
    echo "   cd $SCRIPT_DIR"
    echo "   docker-compose -f docker-compose.openvla.yml up -d"
    echo "   docker-compose -f docker-compose.openvla.yml exec simplerenv-openvla bash"
    echo ""
    echo "2. Using docker run:"
    echo "   docker run --gpus all -it --rm \\"
    echo "     -v $PROJECT_ROOT:/workspace/SimplerEnv-OpenVLA \\"
    echo "     -v $SCRIPT_DIR/checkpoints:/workspace/SimplerEnv-OpenVLA/checkpoints \\"
    echo "     -v $SCRIPT_DIR/openvla:/workspace/SimplerEnv-OpenVLA/openvla \\"
    echo "     -v $SCRIPT_DIR/results:/workspace/SimplerEnv-OpenVLA/results \\"
    echo "     --shm-size=8gb \\"
    echo "     simplerenv-openvla:latest"
    echo ""
else
    echo ""
    echo "❌ Docker build failed!"
    exit 1
fi

