"""Export saved calibration to OpenCV FileStorage YAML without refitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def write_yaml(path, values):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise OSError(f'Cannot write {path}')
    try:
        for key, value in values.items():
            storage.write(key, value)
    finally:
        storage.release()


def export_calibration(model, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stereo = model['stereo']
    rect = stereo['rectification']
    for name, camera in model['cameras'].items():
        write_yaml(output / f'camera_{name}.yaml', {
            'camera_name': name,
            'image_width': model['image_size'][0],
            'image_height': model['image_size'][1],
            'distortion_model': 'plumb_bob',
            'distortion_order': 'k1 k2 p1 p2 k3',
            'camera_matrix': np.asarray(camera['K'], dtype=np.float64),
            'distortion_coefficients': np.asarray(camera['distortion_coefficients'], dtype=np.float64).reshape(1, -1),
            'rectification_matrix': np.asarray(rect[f'R_{name}'], dtype=np.float64),
            'projection_matrix': np.asarray(rect[f'P_{name}'], dtype=np.float64),
            'reprojection_rms_px': camera['rms_px'],
        })
    transform = np.asarray(stereo['B_T_A'], dtype=np.float64)
    write_yaml(output / 'stereo.yaml', {
        'camera_1': 'A', 'camera_2': 'B',
        'convention': stereo['convention'], 'translation_units': 'metres',
        'R': transform[:3, :3], 'T': transform[:3, 3:4],
        'Q': np.asarray(rect['Q'], dtype=np.float64),
        'baseline_mm': stereo['baseline_mm'],
        'reprojection_rms_px': stereo['rms_px'],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    export_calibration(json.loads(args.calibration.read_text()),
                       args.output or args.calibration.parent)
