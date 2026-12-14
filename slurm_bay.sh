#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python -m model.train --dataset PEMSBAY --pretrain "$@"
