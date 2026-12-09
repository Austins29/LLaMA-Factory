"""Greedy forward passes for the reconstructed B4 paired history ablation."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from task4_eval.closed_loop_eval import ModelPolicy

OUT = ROOT / 'task5_experiments/baseline_analysis/results/b45'
CODES = {'MoveAhead': 'F', 'RotateLeft': 'L', 'RotateRight': 'R', 'Done': 'D'}


def run(base):
    rows = json.loads((OUT / 'b4_dual_reconstructed.json').read_text())['rows']
    model = ModelPolicy(str(base), str(ROOT / 'task3_train/saves/final'), dtype='bfloat16', threads=8)
    scores = []
    for mode in ['H4', 'empty']:
        for pair, row in enumerate(rows):
            path = ROOT / row['image']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
            image = Image.open(path).convert('RGB')
            assert image.size == (448, 448)
            for target in row['targets']:
                goal = re.sub(r'(?<!^)(?=[A-Z])', ' ', target['t']).lower()
                action, raw = model.act(image, 'please move to the ' + goal, row['history'] if mode == 'H4' else [])
                assert raw.strip() == action
                score = dict(pair=pair + 1, mode=mode, goal=goal, action=CODES[action], optimal=target['a'])
                scores.append(score)
                print(score, flush=True)
    assert len(scores) == 32
    (OUT / 'history_predictions.json').write_text(json.dumps(scores, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    run(parser.parse_args().base.resolve())
