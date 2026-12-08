#!/usr/bin/env bash
# Installs the two prerequisites for running the LLM-demo container with GPU access:
#   1. Docker Compose v2 (the `docker compose` plugin)
#   2. NVIDIA Container Toolkit (lets containers use the RTX 5090)
#
# Safe to re-run. Needs root: run `sudo ./setup_docker.sh`  (or just `./setup_docker.sh`
# and it will call sudo itself). Add --test to also run a GPU smoke test in a container
# (downloads a ~200 MB CUDA image).
#
# After this finishes, tell Claude and it will build and deploy the container.
set -euo pipefail

SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
RUN_TEST=0; [ "${1:-}" = "--test" ] && RUN_TEST=1

echo "== OS:"; . /etc/os-release; echo "   $PRETTY_NAME (base: ${UBUNTU_CODENAME:-unknown})"
echo "== Docker:"; docker --version || { echo "Docker is not installed. Install Docker first."; exit 1; }

echo
echo "== [1/3] Docker Compose v2 plugin"
if docker compose version >/dev/null 2>&1; then
    echo "   already present: $(docker compose version | head -1)"
else
    $SUDO apt-get update -qq
    # Ubuntu/Mint package name; fall back to Docker's own plugin package name.
    $SUDO apt-get install -y docker-compose-v2 || $SUDO apt-get install -y docker-compose-plugin
    echo "   installed: $(docker compose version | head -1)"
fi

echo
echo "== [2/3] NVIDIA Container Toolkit"
if command -v nvidia-ctk >/dev/null 2>&1 && docker info 2>/dev/null | grep -qi 'Runtimes:.*nvidia'; then
    echo "   already present: $(nvidia-ctk --version | head -1)"
else
    KEYRING=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
        | $SUDO gpg --yes --dearmor -o "$KEYRING"
    # The stable/deb list is distribution-independent (works on Ubuntu and Mint).
    curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
        | sed "s#deb https://#deb [signed-by=$KEYRING] https://#g" \
        | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    $SUDO apt-get update -qq
    $SUDO apt-get install -y nvidia-container-toolkit
    echo "   installed: $(nvidia-ctk --version | head -1)"
fi

echo
echo "== [3/3] Register the NVIDIA runtime with Docker and restart it"
$SUDO nvidia-ctk runtime configure --runtime=docker
$SUDO systemctl restart docker
sleep 3

echo
echo "== Verification"
echo -n "   compose: "; docker compose version | head -1
echo -n "   docker runtimes: "; docker info 2>/dev/null | grep -i 'Runtimes:' || echo "?"
if [ "$RUN_TEST" -eq 1 ]; then
    echo "   GPU smoke test (pulling a small CUDA image)..."
    if docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi \
        | grep -q "RTX 5090"; then
        echo "   GPU visible inside container: OK"
    else
        echo "   WARNING: GPU not visible inside container — check the output above."
    fi
else
    echo "   (skipped container GPU test; re-run with --test to include it)"
fi

echo
echo "== Done. Prerequisites installed."
echo "   Next: tell Claude it's ready, and it will build and deploy the container."
