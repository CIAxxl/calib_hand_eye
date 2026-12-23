"""Validate a fresh session with fixed camera calibration; never refit it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from solve import ROOT, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--calibration', required=True, type=Path)
    args = parser.parse_args()
    session, calibration = args.session.resolve(), args.calibration.resolve()
    if not session.is_relative_to(ROOT) or not calibration.is_relative_to(ROOT):
        raise SystemExit('Paths must be inside dvrk_calib_hand_eye')
    original = calibration.read_bytes()
    model = json.loads(original)
    if session == Path(model['source_session']).resolve():
        raise SystemExit('Use a separate validation session')
    config = json.loads((session / 'session.json').read_text())['config']
    size = (config['width'], config['height'])
    if list(size) != model['image_size'] or config['inner_corners'] != model['board']['inner_corners'] or config['square_mm'] != model['board']['square_mm']:
        raise SystemExit('Resolution or target configuration differs from calibration')
    cameras = {}
    for name in ('A', 'B'):
        if config['cameras'][name] != model['cameras'][name]['device']:
            raise SystemExit(f'Camera {name} device mapping changed')
        cameras[name] = {'K': np.array(model['cameras'][name]['K']),
                         'D': np.array(model['cameras'][name]['distortion_coefficients'])}
    stereo = {k: np.array(v) for k, v in model['stereo']['rectification'].items()}
    transform = np.array(model['stereo']['B_T_A'])
    board = tuple(config['inner_corners'])
    obj = np.zeros((board[0] * board[1], 3), np.float32)
    obj[:, :2] = np.mgrid[:board[0], :board[1]].T.reshape(-1, 2) * config['square_mm'] / 1000
    rows = [json.loads(line) for line in (session / 'pairs.jsonl').read_text().splitlines()]
    objects, points, used, excluded, reversed_ids, per_pair = [], {'A': [], 'B': []}, [], [], [], []
    for row in rows:
        if not row['both_detected']:
            excluded.append(row['pair'])
            continue
        pair = {}
        for name in ('A', 'B'):
            entry = row['cameras'][name]
            im = cv2.imread(str(session / entry['image']))
            p = np.array(entry['corners'], np.float32)
            if im is None or im.shape[:2] != size[::-1] or p.shape != (len(obj), 2) or not np.isfinite(p).all():
                raise RuntimeError(f'Invalid image or corners: pair {row["pair"]}, {name}')
            pair[name] = p
        direct = np.mean(np.linalg.norm(pair['A'] - pair['B'], axis=1))
        reverse = np.mean(np.linalg.norm(pair['A'] - pair['B'][::-1], axis=1))
        if min(direct, reverse) > .1 * np.hypot(*size) or min(direct, reverse) > .5 * max(direct, reverse):
            raise RuntimeError(f'Ambiguous corner ordering: {row["pair"]}')
        if reverse < direct:
            pair['B'] = pair['B'][::-1].copy()
            reversed_ids.append(row['pair'])
        metrics = evaluate([obj], {n: [p] for n, p in pair.items()}, cameras, stereo)
        # Fit target pose in A only, then predict B with the fixed stereo transform.
        ok, rv, tv = cv2.solvePnP(obj, pair['A'], cameras['A']['K'], cameras['A']['D'])
        if not ok:
            raise RuntimeError('Pose solve failed')
        rb = transform[:3, :3] @ cv2.Rodrigues(rv)[0]
        tb = transform[:3, :3] @ tv + transform[:3, 3:4]
        predicted = cv2.projectPoints(obj, cv2.Rodrigues(rb)[0], tb, cameras['B']['K'], cameras['B']['D'])[0].reshape(-1, 2)
        transfer = float(np.sqrt(np.mean(np.sum((predicted - pair['B']) ** 2, axis=1))))
        per_pair.append({'pair': row['pair'], 'skew_ms': row['skew_ms'],
                         'A_to_B_prediction_rms_px': transfer, **metrics})
        objects.append(obj.copy())
        for name, values in points.items():
            values.append(pair[name])
        used.append(row['pair'])
    if not used:
        raise SystemExit('No usable validation pairs')
    metrics = evaluate(objects, points, cameras, stereo)
    report = {
        'calibration': str(calibration), 'calibration_sha256': hashlib.sha256(original).hexdigest(),
        'validation_session': str(session), 'calibration_refitted': False,
        'used_pairs': used, 'excluded_pairs': excluded, 'B_corner_order_reversed_pairs': reversed_ids,
        'metrics': metrics, 'per_pair': per_pair,
        'A_to_B_prediction_rms_px': float(np.sqrt(np.mean([p['A_to_B_prediction_rms_px'] ** 2 for p in per_pair]))),
        'corner_bounds_px': {n: [np.concatenate(p).min(0).tolist(), np.concatenate(p).max(0).tolist()] for n, p in points.items()},
        'limitations': ['Physical focus/zoom stability and upstream correction cannot be verified from metadata.',
                        'Image reprojection does not independently verify board scale or robot accuracy.'],
    }
    assert calibration.read_bytes() == original, 'Calibration was modified'
    output = session / 'validation_report.json'
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(output), 'used': len(used), 'metrics': metrics,
                      'transfer_rms_px': report['A_to_B_prediction_rms_px'],
                      'corner_bounds': report['corner_bounds_px']}, indent=2))


if __name__ == '__main__':
    main()
