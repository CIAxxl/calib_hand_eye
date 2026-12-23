"""Fit stereo intrinsics and evaluate held-out pairs from collect.py sessions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from export_calibration import export_calibration

ROOT = Path(__file__).resolve().parent
CRITERIA = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-8)


def fit(objects, points, size):
    cameras = {}
    for name in ('A', 'B'):
        rms, k, d, rv, tv = cv2.calibrateCamera(
            objects, points[name], size, None, None, criteria=CRITERIA)
        errors = []
        for obj, observed, r, t in zip(objects, points[name], rv, tv):
            predicted = cv2.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=1)))))
        cameras[name] = {'K': k, 'D': d, 'rms': rms, 'rvecs': rv, 'tvecs': tv, 'per_view': errors}
    a, b = cameras['A'], cameras['B']
    rms, _, _, _, _, r, t, e, f = cv2.stereoCalibrate(
        objects, points['A'], points['B'], a['K'], a['D'], b['K'], b['D'], size,
        flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRITERIA)
    ra, rb, pa, pb, q, _, _ = cv2.stereoRectify(
        a['K'], a['D'], b['K'], b['D'], size, r, t, alpha=0)
    return cameras, {'rms': rms, 'R': r, 'T': t, 'E': e, 'F': f,
                     'R_A': ra, 'R_B': rb, 'P_A': pa, 'P_B': pb, 'Q': q}


def evaluate(objects, points, cameras, stereo):
    result = {}
    for name in ('A', 'B'):
        cam = cameras[name]
        errors = []
        for obj, observed in zip(objects, points[name]):
            ok, r, t = cv2.solvePnP(obj, observed, cam['K'], cam['D'])
            if not ok:
                raise RuntimeError('Held-out pose estimation failed')
            predicted = cv2.projectPoints(obj, r, t, cam['K'], cam['D'])[0].reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum((predicted - observed) ** 2, axis=1)))))
        result[name] = {'pose_fit_rms_px': float(np.sqrt(np.mean(np.square(errors)))), 'per_view_rms_px': errors}
    # Rectification can be horizontal or vertical; compare the non-disparity axis.
    disparity_axis = int(abs(stereo['P_B'][1, 3]) > abs(stereo['P_B'][0, 3]))
    errors = []
    for a, b in zip(points['A'], points['B']):
        rect = []
        for name, p in [('A', a), ('B', b)]:
            cam = cameras[name]
            rect.append(cv2.undistortPoints(p.reshape(-1, 1, 2), cam['K'], cam['D'],
                                          R=stereo[f'R_{name}'], P=stereo[f'P_{name}']).reshape(-1, 2))
        errors.extend((rect[0][:, 1-disparity_axis] - rect[1][:, 1-disparity_axis]).tolist())
    errors = np.abs(errors)
    result['rectified_epipolar_error_px'] = {
        'rms': float(np.sqrt(np.mean(errors**2))), 'median': float(np.median(errors)),
        'p95': float(np.percentile(errors, 95)), 'max': float(errors.max()),
        'axis': 'vertical' if disparity_axis == 0 else 'horizontal'}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    session = args.session.resolve()
    if not session.is_relative_to(ROOT):
        raise SystemExit('Session must be inside dvrk_calib_hand_eye')
    metadata = json.loads((session / 'session.json').read_text())
    config = metadata['config']
    size = (config['width'], config['height'])
    rows = [json.loads(line) for line in (session / 'pairs.jsonl').read_text().splitlines()]
    board = tuple(config['inner_corners'])
    obj = np.zeros((board[0] * board[1], 3), np.float32)
    obj[:, :2] = np.mgrid[:board[0], :board[1]].T.reshape(-1, 2) * config['square_mm'] / 1000
    valid, excluded, reversed_pairs = [], [], []
    for row in rows:
        if not row['both_detected']:
            excluded.append(row['pair'])
            continue
        for name in ('A', 'B'):
            entry = row['cameras'][name]
            points = np.array(entry['corners'], np.float32)
            image = cv2.imread(str(session / entry['image']))
            if image is None or image.shape[:2] != size[::-1]:
                raise RuntimeError(f'Missing image or wrong resolution: {entry["image"]}')
            if points.shape != (len(obj), 2) or not np.isfinite(points).all():
                raise RuntimeError(f'Invalid corner array in pair {row["pair"]}')
        # This endoscope has similarly oriented, strongly overlapping images.
        # A plain board permits a 180-degree index reversal. Resolve only when
        # one ordering has a clearly smaller displacement; fail on ambiguity.
        a = np.array(row['cameras']['A']['corners'])
        b = np.array(row['cameras']['B']['corners'])
        direct = float(np.mean(np.linalg.norm(a - b, axis=1)))
        reverse = float(np.mean(np.linalg.norm(a - b[::-1], axis=1)))
        if min(direct, reverse) > .1 * np.hypot(*size) or min(direct, reverse) > .5 * max(direct, reverse):
            raise RuntimeError(f'Ambiguous stereo corner order in pair {row["pair"]}; inspect manually')
        if reverse < direct:
            row['cameras']['B']['corners'] = row['cameras']['B']['corners'][::-1]
            reversed_pairs.append(row['pair'])
        valid.append(row)
    if len(valid) < 20:
        raise SystemExit('Need at least 20 detected pairs for fitting plus a held-out check')

    def subset(indices):
        return ([obj.copy() for _ in indices],
                {name: [np.array(valid[i]['cameras'][name]['corners'], np.float32)
                        for i in indices] for name in ('A', 'B')})

    test = [i for i in range(len(valid)) if i % 5 == 2]
    train = [i for i in range(len(valid)) if i not in test]
    train_obj, train_pts = subset(train)
    cameras_train, stereo_train = fit(train_obj, train_pts, size)
    test_obj, test_pts = subset(test)
    held_out = evaluate(test_obj, test_pts, cameras_train, stereo_train)
    all_obj, all_pts = subset(list(range(len(valid))))
    cameras, stereo = fit(all_obj, all_pts, size)
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = stereo['R'], stereo['T'].ravel()
    result = {
        'status': 'provisional_pending_review_and_independent_validation',
        'source_session': str(session), 'image_size': list(size),
        'board': {'inner_corners': list(board), 'square_mm': config['square_mm']},
        'used_pairs': [r['pair'] for r in valid], 'excluded_detection_failed_pairs': excluded,
        'B_corner_order_reversed_pairs': reversed_pairs,
        'corner_order_assumption': 'Similarly oriented overlapping endoscope views; choose clearly smaller inter-eye corner displacement. Original detections preserved in pairs.jsonl.',
        'left_right_mapping': config['left_right_mapping'],
        'upstream_rectification': config['upstream_rectification'],
        'cameras': {},
        'stereo': {'rms_px': float(stereo['rms']), 'baseline_mm': float(np.linalg.norm(stereo['T']) * 1000),
                   'B_T_A': transform.tolist(), 'translation_units': 'metres',
                   'convention': 'p_B = R @ p_A + T; OpenCV optical frames: x right, y down, z forward'},
        'held_out_validation': {
            'training_pairs': [valid[i]['pair'] for i in train], 'test_pairs': [valid[i]['pair'] for i in test],
            'note': 'Every fifth detected pair held out; same session, not an independent acquisition. Intrinsics fixed during test pose fitting.',
            **held_out},
        'full_fit_validation': evaluate(all_obj, all_pts, cameras, stereo),
    }
    for name, cam in cameras.items():
        normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in cam['rvecs']])
        tilt = np.rad2deg(np.arccos(np.clip(np.abs(normals[:, 2]), 0, 1)))
        all_corners = np.concatenate(all_pts[name])
        result['cameras'][name] = {
            'device': config['cameras'][name], 'K': cam['K'].tolist(),
            'distortion_coefficients': cam['D'].ravel().tolist(),
            'distortion_order': ['k1', 'k2', 'p1', 'p2', 'k3'], 'model': 'opencv_pinhole',
            'rms_px': float(cam['rms']), 'per_view_rms_px': dict(zip(result['used_pairs'], cam['per_view'])),
            'observed_corner_bounds_px': [all_corners.min(0).tolist(), all_corners.max(0).tolist()],
            'estimated_board_tilt_deg_range': [float(tilt.min()), float(tilt.max())],
            'train_subset_K': cameras_train[name]['K'].tolist(),
        }
    result['stereo']['rectification'] = {k: stereo[k].tolist() for k in ('R_A', 'R_B', 'P_A', 'P_B', 'Q')}
    output = session / 'calibration'
    output.mkdir(exist_ok=True)
    (output / 'camera_calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    export_calibration(result, output)
    for name in ('A', 'B'):
        image = cv2.imread(str(session / valid[test[0]]['cameras'][name]['image']))
        cam = cameras[name]
        mx, my = cv2.initUndistortRectifyMap(cam['K'], cam['D'], stereo[f'R_{name}'],
                                          stereo[f'P_{name}'], size, cv2.CV_32FC1)
        rect = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
        for y in range(0, size[1], 40):
            cv2.line(rect, (0, y), (size[0]-1, y), (0, 255, 0), 1)
        if not cv2.imwrite(str(output / f'rectified_{name}.png'), rect):
            raise RuntimeError('Could not save rectification preview')
    print(json.dumps({'output': str(output), 'used': len(valid), 'excluded': excluded,
                      'rms_px': {n: c['rms'] for n, c in cameras.items()},
                      'stereo_rms_px': stereo['rms'], 'baseline_mm': result['stereo']['baseline_mm'],
                      'held_out': held_out}, indent=2))


if __name__ == '__main__':
    main()
