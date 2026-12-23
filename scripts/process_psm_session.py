#!/usr/bin/env python3
"""Detect cylindrical markers and solve a recorded ROS 2 PSM session offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
import yaml

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE / 'cylmarker'))
from calib_hand_eye import calibrate_ax_yb, get_bPSM_T_j4


def validate_transform(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1])
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1)):
        raise ValueError('Invalid rigid transform')
    return value


def solve_pairs(A, B):
    if len(A) < 3 or len(A) != len(B):
        raise ValueError('At least three matched poses are required; collect 15–20 diverse poses.')
    A = [validate_transform(a) for a in A]
    B = [validate_transform(b) for b in B]
    rotation_vectors = np.array([cv.Rodrigues(a[:3, :3] @ A[0][:3, :3].T)[0].ravel() for a in A[1:]])
    excitation = np.linalg.svd(rotation_vectors, compute_uv=False)
    if excitation[1] < 0.02:
        raise ValueError('Insufficient rotation about independent axes for calibration.')
    X, Y = calibrate_ax_yb(A, B)  # base_T_j4 * j4_T_marker = base_T_cam * cam_T_marker
    validate_transform(X)
    validate_transform(Y)
    residuals = []
    for a, b in zip(A, B):
        predicted, observed = a @ X, Y @ b
        angle = np.linalg.norm(cv.Rodrigues(predicted[:3, :3] @ observed[:3, :3].T)[0])
        residuals.append([float(np.linalg.norm(predicted[:3, 3] - observed[:3, 3]) * 1000), float(np.degrees(angle))])
    return dict(basePSM_T_cam=Y.tolist(), cam_T_basePSM=np.linalg.inv(Y).tolist(),
                j4_T_marker=X.tolist(), rotation_excitation_singular_values=excitation.tolist(),
                translation_rms_mm=float(np.sqrt(np.mean(np.square(np.array(residuals)[:, 0])))),
                rotation_rms_deg=float(np.sqrt(np.mean(np.square(np.array(residuals)[:, 1])))),
                residuals_mm_deg=residuals)


def process(session, settings, output):
    from cylmarker import keypoints
    from cylmarker.load_data import load_yaml_data
    from cylmarker.pose_estimation import img_segmentation
    records = yaml.safe_load((session / 'joint_recorded.yaml').read_text())
    if not isinstance(records, dict) or not records:
        raise ValueError('No recorded joints')
    meta = json.loads((session / 'session.json').read_text())
    config, camera, pattern, marker = [load_yaml_data(str(settings / f)) for f in
        ('config.yaml', 'camera_calibration.yaml', 'pattern.yaml', 'marker.yaml')]
    K, distortion = np.asarray(camera['intrinsic'], dtype=float), np.asarray(camera['distortion'], dtype=float)
    output.mkdir(parents=True, exist_ok=False)
    report = {'session': str(session), 'units': 'metres', 'status': 'not_solved',
              'settings_sha256': {f: hashlib.sha256((settings / f).read_bytes()).hexdigest() for f in
                  ('config.yaml', 'camera_calibration.yaml', 'pattern.yaml', 'marker.yaml')},
              'detector_config': config, 'frames': [], 'notes': ['Residuals are in-sample, not independent validation.',
                  'Requires fixed camera/base, rigid marker, correct marker scale and camera intrinsics.',
                  'Legacy captures do not include per-pair timestamps; synchronization cannot be verified.']}
    A, B, labels = [], [], []
    cv.setRNGSeed(0)
    for label, entry in sorted(records.items()):
        label = str(label)
        if Path(label).name != label:
            raise ValueError('Invalid frame label')
        joints = np.asarray(entry['PSM']['joints'], dtype=float)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError(f'Invalid joints: {label}')
        path = session / 'cam_recorded' / f'{label}.png'
        im = cv.imread(str(path))
        if im is None or list(im.shape) != meta['image_shape']:
            raise ValueError(f'Missing image or unexpected dimensions: {path}')
        im = cv.undistort(im, K, distortion)
        bg, fg = img_segmentation.marker_segmentation(im, config)
        row = {'id': label, 'status': 'marker_not_detected'}
        report['frames'].append(row)
        # Record the failure stage so an undetected pattern is not mistaken
        # for missing input data. Masks are derived outputs only.
        pt = None
        row['detection_stage'] = 'green_background_missing'
        if bg is not None:
            cv.imwrite(str(output / f'{label}_background.png'), bg)
            cv.imwrite(str(output / f'{label}_features.png'), fg)
            minimum = config['min_detected_sqnc']
            length = len(pattern['sequence_0']['code'])
            components = keypoints.get_connected_components(fg, minimum * length)
            row['detection_stage'] = 'insufficient_features'
            if components is not None:
                row['feature_count'] = len(components)
                sequences = keypoints.group_keypoint_in_sequences(
                    im, components, config['max_angle_diff_group'], length, minimum)
                row['detection_stage'] = 'insufficient_complete_sequences'
                if sequences is not None:
                    row['sequence_count'] = len(sequences.list_sqnc)
                    identified = keypoints.identify_sequence_and_keypoints(
                        im, sequences, config['max_angle_diff_label'], pattern,
                        length, minimum, marker)
                    row['matched_sequence_count'] = len(sequences.get_identified_sqnc_list())
                    row['detection_stage'] = 'pattern_codes_not_matched'
                    if identified is not None:
                        pt = keypoints.remove_outlier_sequences(
                            identified, len(pattern)-1, minimum, len(pattern)//2)
                        row['detection_stage'] = 'inconsistent_sequence_positions' if pt is None else 'matched'
        if pt is not None:
            xyz, uv = pt.get_data_for_pnp_solver()
            valid, r, t, inliers = cv.solvePnPRansac(xyz, uv, K, None, iterationsCount=1000,
                reprojectionError=3.0, confidence=0.9999, flags=cv.SOLVEPNP_SQPNP)
            row['status'] = 'pnp_failed'
            if valid and inliers is not None and len(inliers) >= 6:
                ids = inliers.ravel()
                projected = cv.projectPoints(xyz, r, t, K, None)[0].reshape(-1, 2)
                observed = uv.reshape(-1, 2)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = cv.Rodrigues(r)[0], t.ravel() * .001
                if np.min((xyz.reshape(-1, 3) @ T[:3, :3].T + t.ravel())[:, 2]) <= 0:
                    row['status'] = 'behind_camera'
                else:
                    row.update(status='used', inliers=len(ids), points=len(xyz),
                        reprojection_rms_px=float(np.sqrt(np.mean(np.sum((projected[ids]-observed[ids])**2, axis=1)))))
                    A.append(get_bPSM_T_j4(joints)); B.append(T); labels.append(label)
                    np.savetxt(output / f'{label}.txt', T, delimiter=',')
                    for p, q in zip(observed, projected):
                        cv.circle(im, tuple(np.rint(p).astype(int)), 3, (0,255,0), 1)
                        cv.circle(im, tuple(np.rint(q).astype(int)), 2, (0,0,255), 1)
        cv.putText(im, f'{label}: {row["status"]}', (20,35), 0, .8, (0,255,255), 2)
        cv.imwrite(str(output / f'{label}_overlay.jpg'), im)
        print(f'{label}: {row["status"]}', flush=True)
    try:
        report.update(solve_pairs(A, B))
        report.update(status='candidate_requires_validation', used_ids=labels)
    except ValueError as exc:
        report['error'] = str(exc)
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k in ('status','error','translation_rms_mm','rotation_rms_deg')}, indent=2))
    return 0 if report['status'] == 'candidate_requires_validation' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--settings', type=Path, default=PACKAGE)
    parser.add_argument('--output', type=Path, help='New output directory; never overwrites raw data or an earlier result')
    args = parser.parse_args()
    return process(args.session.resolve(), args.settings.resolve(), args.output or args.session / 'hand_eye')


if __name__ == '__main__':
    raise SystemExit(main())
