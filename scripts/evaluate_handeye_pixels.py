#!/usr/bin/env python3
"""Evaluate robot-predicted marker pixels against decoded feature centers."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import cv2 as cv
import numpy as np

from process_psm_session import get_bPSM_T_j4, solve_pairs, validate_transform, PACKAGE
sys.path.insert(0, str(PACKAGE / 'cylmarker'))
from cylmarker import keypoints
from cylmarker.load_data import load_yaml_data
from cylmarker.pose_estimation import img_segmentation


def stats(errors):
    e = np.asarray(errors, dtype=float)
    if not len(e):
        return {'count': 0}
    return dict(count=len(e), rms_px=float(np.sqrt(np.mean(e**2))),
                mean_px=float(np.mean(e)), median_px=float(np.median(e)),
                p95_px=float(np.percentile(e, 95)), max_px=float(np.max(e)))


def detect(image, config, pattern, marker):
    bg, fg = img_segmentation.marker_segmentation(image, config)
    if bg is None:
        raise ValueError('No marker background')
    minimum = config['min_detected_sqnc']
    length = len(pattern['sequence_0']['code'])
    points = keypoints.get_connected_components(fg, minimum * length)
    if points is None:
        raise ValueError('Insufficient features')
    seq = keypoints.group_keypoint_in_sequences(image, points, config['max_angle_diff_group'], length, minimum)
    if seq is None:
        raise ValueError('Insufficient complete sequences')
    seq = keypoints.identify_sequence_and_keypoints(image, seq, config['max_angle_diff_label'], pattern, length, minimum, marker)
    if seq is None:
        raise ValueError('Pattern not decoded')
    seq = keypoints.remove_outlier_sequences(seq, len(pattern)-1, minimum, len(pattern)//2)
    if seq is None:
        raise ValueError('Inconsistent sequences')
    return seq.get_data_for_pnp_solver()


def project(fit, base_T_shaft, points_m, K, distortion):
    camera_T_marker = (validate_transform(fit['cam_T_basePSM']) @ base_T_shaft
                       @ validate_transform(fit['j4_T_marker']))
    camera_points = points_m @ camera_T_marker[:3, :3].T + camera_T_marker[:3, 3]
    if np.any(camera_points[:, 2] <= 0):
        raise ValueError('Predicted point behind camera')
    return cv.projectPoints(camera_points, np.zeros(3), np.zeros(3), K, distortion)[0].reshape(-1, 2)


def evaluate(session, output, calibration=None):
    report_path = session / 'report.json'
    source = json.loads(report_path.read_text())
    fit = json.loads(calibration.read_text()) if calibration else source
    rows = source['selected']
    configs = [load_yaml_data(str(session / 'settings' / name)) for name in
               ['config.yaml', 'camera_calibration.yaml', 'pattern.yaml', 'marker.yaml']]
    config, intrinsics, pattern, marker = configs
    K = np.asarray(intrinsics['intrinsic'], dtype=float)
    D = np.asarray(intrinsics['distortion'], dtype=float)
    A = [get_bPSM_T_j4(row['joints']) for row in rows]
    B = [np.loadtxt(row['marker_pose'], delimiter=',') for row in rows]
    output.mkdir(parents=True, exist_ok=False)
    pooled = {name: [] for name in ['raw_all', 'raw_pnp_inliers', 'undistorted_all', 'undistorted_pnp_inliers', 'loo_raw_all', 'loo_raw_pnp_inliers']}
    frames, point_rows, thumbnails = [], [], []
    for i, row in enumerate(rows):
        label = row['label']
        raw = cv.imread(str(session / 'cam_recorded' / f'{label}.png'))
        if raw is None:
            raise ValueError(f'Missing image: {label}')
        undistorted = cv.undistort(raw, K, D)
        xyz, uv = detect(undistorted, config, pattern, marker)
        observed_u = uv.reshape(-1, 2).astype(float)
        # PnP only supplies an independently defined detector-outlier mask.
        # Its estimated camera pose is NEVER used for the evaluated projection.
        cv.setRNGSeed(0)
        ok, _, _, ids = cv.solvePnPRansac(xyz, uv, K, None, iterationsCount=1000,
                                         reprojectionError=3., confidence=.9999, flags=cv.SOLVEPNP_SQPNP)
        keep = np.zeros(len(xyz), dtype=bool)
        if ok and ids is not None:
            keep[ids.ravel()] = True
        points_m = xyz.reshape(-1, 3).astype(float) * .001
        # Detector operates on undistorted images. Map observed centers back to
        # raw-image coordinates, rather than comparing mismatched pixel spaces.
        rays = (np.column_stack([observed_u, np.ones(len(uv))]) @ np.linalg.inv(K).T)
        observed_raw = cv.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
        predicted_raw = project(fit, A[i], points_m, K, D)
        predicted_u = project(fit, A[i], points_m, K, None)
        loo = solve_pairs(A[:i]+A[i+1:], B[:i]+B[i+1:])
        loo_raw = project(loo, A[i], points_m, K, D)
        er = np.linalg.norm(predicted_raw-observed_raw, axis=1)
        eu = np.linalg.norm(predicted_u-observed_u, axis=1)
        el = np.linalg.norm(loo_raw-observed_raw, axis=1)
        values = dict(raw_all=er, raw_pnp_inliers=er[keep], undistorted_all=eu,
                      undistorted_pnp_inliers=eu[keep], loo_raw_all=el, loo_raw_pnp_inliers=el[keep])
        for key, val in values.items():
            pooled[key].extend(val.tolist())
        frames.append(dict(id=label, points=len(er), pnp_inliers=int(keep.sum()),
                           **{key: stats(val) for key, val in values.items()}))
        for j in range(len(er)):
            point_rows.append(dict(frame=label, point_index=j, pnp_inlier=bool(keep[j]),
                marker_x_m=points_m[j,0], marker_y_m=points_m[j,1], marker_z_m=points_m[j,2],
                detected_x_px=observed_raw[j,0], detected_y_px=observed_raw[j,1],
                predicted_x_px=predicted_raw[j,0], predicted_y_px=predicted_raw[j,1],
                error_px=er[j], loo_error_px=el[j]))
            p, q = tuple(np.rint(observed_raw[j]).astype(int)), tuple(np.rint(predicted_raw[j]).astype(int))
            cv.line(raw, p, q, (0, 255, 255), 1)
            cv.circle(raw, p, 3, (0,255,0) if keep[j] else (255,0,255), 1)
            cv.drawMarker(raw, q, (0,0,255), cv.MARKER_CROSS, 7, 1)
        cv.putText(raw, f'{label}: hand-eye RMS {stats(er[keep]).get("rms_px", float("nan")):.2f}px', (15,30), 0, .65, (0,255,255), 2)
        cv.imwrite(str(output / f'{label}_overlay.jpg'), raw)
        thumbnails.append(cv.resize(raw, (384,216)))
    while len(thumbnails) % 4:
        thumbnails.append(np.zeros_like(thumbnails[0]))
    cv.imwrite(str(output / 'contact_sheet.jpg'), np.vstack([np.hstack(thumbnails[k:k+4]) for k in range(0,len(thumbnails),4)]))
    with (output / 'points.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(point_rows[0])); writer.writeheader(); writer.writerows(point_rows)
    result = dict(source=str(session), calibration=str(calibration or report_path),
        calibration_sha256=hashlib.sha256((calibration or report_path).read_bytes()).hexdigest(),
        frame_count=len(rows), formula='p_camera = cam_T_basePSM @ base_T_j4(q) @ j4_T_marker @ p_marker; pixel = project(K, D, p_camera)',
        units='3D points converted from marker millimetres to metres; pixel errors are Euclidean 2D distances.',
        notes=['No per-frame PnP pose is used for predicted pixels.',
               'PnP inliers use the detector RANSAC mask, never a threshold on hand-eye residuals; all matches also reported.',
               'Centers are detected in undistorted images and mapped back through distortion for raw-image metrics.',
               'Full-fit metrics reuse calibration frames. Leave-one-pose-out refits both hand-eye and marker attachment without the evaluated pose.',
               'Leave-one-out is internal validation; detector settings and correspondences are not independently held out.',
               'Not a test of tool-tip positioning or camera/robot synchronization.'],
        summary={key:stats(val) for key,val in pooled.items()}, frames=frames)
    (output / 'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(frames=len(rows),summary=result['summary']),indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--calibration',type=Path)
    args=parser.parse_args()
    evaluate(args.session.resolve(),args.output.resolve(),args.calibration.resolve() if args.calibration else None)
