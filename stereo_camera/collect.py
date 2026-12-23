"""Camera-only calibration collection. All output stays beside this script."""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


class Timing:
    """Minimal capture timing metadata for standalone OpenCV/V4L2 use."""

    def __init__(self, sequence, timestamp_ns):
        self.driver_sequence = sequence
        self.driver_timestamp_ns = timestamp_ns
        self.driver_clock = "host_monotonic"
        self.host_dequeue_monotonic_ns = timestamp_ns
        self.driver_error = False

    def row(self):
        return {
            "driver_sequence": self.driver_sequence,
            "driver_timestamp_ns": self.driver_timestamp_ns,
            "driver_clock": self.driver_clock,
            "host_dequeue_monotonic_ns": self.host_dequeue_monotonic_ns,
        }


class Stream:
    def __init__(self, name, path, config):
        self.name = name
        self.path = path
        self.config = config
        self.capture = None
        self.sequence = 0
        self.frames = deque(maxlen=12)
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.error = None
        self.thread = None

    def start(self):
        self.capture = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.config['fourcc']))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config['width'])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config['height'])
        self.capture.set(cv2.CAP_PROP_FPS, self.config['fps'])
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.capture.isOpened():
            raise RuntimeError(f'Could not open camera {self.name}: {self.path}')
        info = {
            'name': self.name,
            'device': self.path,
            'width': int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': float(self.capture.get(cv2.CAP_PROP_FPS)),
        }
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        return info

    def run(self):
        try:
            while not self.stop.is_set():
                ok, im = self.capture.read()
                if not ok:
                    raise RuntimeError(f'Camera {self.name} read failed')
                timing = Timing(self.sequence, time.monotonic_ns())
                self.sequence += 1
                with self.lock:
                    self.frames.append((im, timing))
        except Exception as exc:  # noqa: BLE001 - propagate worker failures to the UI
            self.error = exc

    def snapshot(self):
        if self.error:
            raise RuntimeError(str(self.error))
        with self.lock:
            return list(self.frames)

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError('Capture thread did not stop')
        if self.capture is not None:
            self.capture.release()


def pair(streams):
    a, b = [s.snapshot() for s in streams]
    if not a or not b:
        return None
    # Match recent frames in the same driver clock; never imply hardware sync.
    def stamp(frame):
        t = frame[1]
        return t.driver_timestamp_ns if t.driver_clock == 'monotonic' else t.host_dequeue_monotonic_ns
    aa = a[-1]
    bb = min(b, key=lambda f: abs(stamp(f) - stamp(aa)))
    return aa, bb, abs(stamp(aa) - stamp(bb)) / 1e6


def detect(im, board):
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(
        gray, board, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if ok:
        corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                  (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, .001))
    else:
        ok, corners = cv2.findChessboardCornersSB(gray, board, cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners.reshape(-1, 2).tolist() if ok else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='check one pair, without writing files or opening a window')
    args = parser.parse_args()
    config = json.loads((ROOT / 'record_config.json').read_text())
    board = tuple(config['inner_corners'])
    streams = [Stream(n, p, config) for n, p in config['cameras'].items()]
    try:
        info = [s.start() for s in streams]
        for item in info:
            if abs(item['fps'] - config['fps']) > .1:
                raise RuntimeError(f"Unexpected negotiated rate: {item}")
        print(json.dumps({'negotiated': info}), flush=True)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            frames = pair(streams)
            if frames and all(len(s.snapshot()) >= 10 for s in streams):
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Both cameras must deliver frames before collection')
        if args.check:
            print(json.dumps({'skew_ms': frames[2], 'detected': [
                detect(f[0], board) is not None for f in frames[:2]]}), flush=True)
            return
        out = ROOT / 'data' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out.mkdir(parents=True, exist_ok=False)
        (out / 'session.json').write_text(json.dumps({
            'config': config, 'negotiated': info,
            'note': 'Unsynchronized capture cards. Hold board still when saving. Detection is not calibration validation.'
        }, indent=2) + '\n')
        print(f'SESSION {out}', flush=True)
        print('SPACE: save pair | A: toggle automatic collection | Q: finish', flush=True)
        window = 'dVRK calibration: SPACE save | A auto | Q finish'
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 460)
        count, good, auto = 0, 0, False
        last_save = time.monotonic()
        status = 'Hold still, then SPACE to save. A enables capture every 3 seconds.'
        previous_sequences = None
        while True:
            frames = pair(streams)
            if frames is None:
                raise RuntimeError('Camera stream lost')
            if any(time.monotonic_ns() - f[1].host_dequeue_monotonic_ns > 2e9 for f in frames[:2]):
                raise RuntimeError('Camera frame is stale')
            views = []
            for name, f in zip(config['cameras'], frames[:2]):
                view = cv2.resize(f[0], (640, 360))
                cv2.putText(view, f'Camera {name} (eye unverified)', (12, 28), 0, .7, (0,255,255), 2)
                views.append(view)
            canvas = np.vstack([np.hstack(views), np.zeros((90, 1280, 3), np.uint8)])
            cv2.putText(canvas, f'Saved {count} | both detected {good} | AUTO {auto} | skew {frames[2]:.1f} ms',
                        (12, 388), 0, .65, (255,255,255), 1)
            cv2.putText(canvas, status, (12, 423), 0, .55, (0,255,255), 1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(15) & 255
            if key in (ord('q'), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord('a'):
                auto = not auto
                last_save = time.monotonic()
            if count > 0 and key != 32 and not (auto and time.monotonic() - last_save >= config['auto_interval_seconds']):
                continue
            sequences = [f[1].driver_sequence for f in frames[:2]]
            if sequences == previous_sequences or frames[2] > 25:
                status = 'Pair skipped: duplicate or timestamp gap above 25 ms.'
                continue
            # Save the exact matched images, not later frames from the preview.
            corners = [detect(f[0], board) for f in frames[:2]]
            count += 1
            good += int(all(c is not None for c in corners))
            record = {'pair': count, 'skew_ms': frames[2], 'both_detected': all(c is not None for c in corners), 'cameras': {}}
            for name, frame, points in zip(config['cameras'], frames[:2], corners):
                filename = f'{count:04d}_{name}.png'
                if not cv2.imwrite(str(out / filename), frame[0]):
                    raise RuntimeError(f'Failed to save {filename}')
                record['cameras'][name] = {'image': filename, 'timing': frame[1].row(), 'corners': points}
            with (out / 'pairs.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')
            previous_sequences = sequences
            last_save = time.monotonic()
            status = f"Pair {count}: " + ('corners detected in BOTH cameras' if record['both_detected'] else 'UNVERIFIED: corner detection failed; images retained')
            print(status, flush=True)
        print(f'Finished: {count} pairs, {good} with both boards detected. {out}', flush=True)
    finally:
        for stream in streams:
            stream.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
