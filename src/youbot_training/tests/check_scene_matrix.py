#!/usr/bin/env python3
"""Check that the requested case matrix has real driving evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from run_scene_matrix import METHODS, SCENES

PREDICTIVE = ('kalman','potential')
REPEATED = ('original','near_wall','multi_dynamic','complex')
REPEAT_SEEDS = (101,202,303)


def inspect(report):
    """Проверяет наличие записей, безопасность номинальных прогонов и повторы."""
    runs = defaultdict(list)
    for row in report:
        key = row['scene'],row['method'],row['seed']
        if row.get('execute') and row.get('status') in ('goal_reached','timeout_or_interrupted'):
            runs[key].append(row)
    missing_cases,unsafe_cases,missing_repeats,track_gaps = [],[],[],[]
    for scene in (name for name in SCENES if name != 'replanning'):
        for method in METHODS:
            key = scene,method,42
            if key not in runs:
                missing_cases.append(key)
            elif method in PREDICTIVE:
                safe = [trial for trial in runs[key] if trial.get('safe_success')]
                if not safe:
                    unsafe_cases.append(key)
                elif not any(len(trial['predictions'])==trial['parameters']['dynamic_obstacle_count']
                             and all(any(h['count'] for h in metric['horizons'].values())
                                     for metric in trial['predictions'].values())
                             for trial in safe):
                    track_gaps.append(key)
    for scene in REPEATED:
        for method in PREDICTIVE:
            for seed in REPEAT_SEEDS:
                key = scene,method,seed
                if key not in runs:
                    missing_repeats.append(key)
    return dict(nominal_missing=missing_cases,nominal_predictive_safety_pending=unsafe_cases,
                nominal_per_object_evidence_pending=track_gaps,repeats_missing=missing_repeats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparison',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    verdict = inspect(json.loads(args.comparison.read_text()))
    payload = json.dumps(verdict,ensure_ascii=False,indent=2)
    if args.output:
        with args.output.open('x') as stream:
            stream.write(payload+'\n')
    print(payload)
    return int(any(verdict.values()))


if __name__ == '__main__':
    raise SystemExit(main())
