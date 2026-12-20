#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
if [[ "${1:-}" == --small ]]; then
    uv run --no-project --python 3.11 --with mlx-lm python pilot.py --small
else
    uv run --no-project --python 3.11 --with mlx-vlm python pilot.py
fi
