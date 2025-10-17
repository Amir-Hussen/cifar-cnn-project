
#!/usr/bin/env bash
set -e

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

python -m src.train --data-dir ./data --epochs 50 --batch-size 64 --lr 0.05 --weight-decay 1e-4
