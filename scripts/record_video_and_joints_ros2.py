#!/usr/bin/env python3
"""Record continuous camera video and ROS 2 PSM joints for offline frame selection."""
import argparse
from datetime import datetime
import json
import signal
import threading
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
import yaml

from record_image_and_joints_ros2 import PACKAGE, EXPECTED_JOINTS, open_camera


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + '\n')


class JointRecorder(Node):
    def __init__(self, arm, topic, stream):
        super().__init__(f'{arm.lower()}_calibration_video_recorder')
        self.stream = stream
        self.count = 0
        self.latest_ns = None
        self.create_subscription(JointState, topic, self.receive, qos_profile_sensor_data)

    def receive(self, msg):
        received = time.monotonic_ns()
        if list(msg.name) != EXPECTED_JOINTS or len(msg.position) != 6:
            self.get_logger().error('Unexpected joint names/order; sample rejected')
            return
        positions = list(msg.position)
        if not all(float('-inf') < x < float('inf') for x in positions):
            return
        write_row(self.stream, dict(index=self.count, host_monotonic_ns=received,
            ros_stamp_ns=msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec,
            frame_id=msg.header.frame_id, positions=positions))
        self.count += 1
        self.latest_ns = received


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('PSM1', 'PSM2'), default='PSM1',
                        help='Arm to record; subscribes to /<arm>/measured_js (default: PSM1)')
    parser.add_argument('--camera-device', help='Override capture device; recorded in session metadata')
    parser.add_argument('--preview', action='store_true', help='Show preview; Q finishes')
    parser.add_argument('--duration', type=float, default=0, help='Seconds after first joint sample; 0 until stopped')
    parser.add_argument('--output-root', type=Path, default=PACKAGE / 'data')
    args = parser.parse_args()
    if args.duration < 0:
        parser.error('--duration must be nonnegative')
    config = yaml.safe_load((PACKAGE / 'config.yaml').read_text())['ros2']
    config['measured_js'] = f'/{args.arm}/measured_js'
    if args.camera_device:
        config['camera_device'] = args.camera_device
    stop = threading.Event()
    rclpy.init()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    camera = writer = node = thread = None
    session = None
    frames = 0
    started = None
    state = 'interrupted'
    try:
        camera, camera_info = open_camera(config)
        session = args.output_root / (f'{args.arm.lower()}_video_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        session.mkdir(parents=True, exist_ok=False)
        metadata = dict(arm=args.arm, camera=camera_info, camera_device=config['camera_device'],
            joint_topic=config['measured_js'], joint_names=EXPECTED_JOINTS,
            image_shape=[config['camera_height'], config['camera_width'], 3],
            codec='FFV1', video='video.avi', status='recording',
            timing='Host monotonic receive times, not exposure times. Select stationary holds; camera latency is uncalibrated.',
            host_start_unix_ns=time.time_ns(), host_start_monotonic_ns=time.monotonic_ns())
        (session / 'session.json').write_text(json.dumps(metadata, indent=2) + '\n')
        writer = cv2.VideoWriter(str(session / 'video.avi'), cv2.VideoWriter_fourcc(*'FFV1'),
            camera_info['fps'], (camera_info['width'], camera_info['height']))
        if not writer.isOpened():
            raise RuntimeError('FFV1 video writer failed to open')
        with (session / 'joints.jsonl').open('w', buffering=1) as joints, (session / 'frames.jsonl').open('w', buffering=1) as timestamps:
            node = JointRecorder(args.arm, config['measured_js'], joints)
            def spin():
                try:
                    while not stop.is_set() and rclpy.ok():
                        rclpy.spin_once(node, timeout_sec=.1)
                except Exception as exc:
                    print(f'ROS subscriber failed: {exc}', flush=True)
                    stop.set()
            thread = threading.Thread(target=spin)
            thread.start()
            print(f'SESSION {session}', flush=True)
            print(f'Waiting for {args.arm} on {config["measured_js"]}. Video is saved continuously; start dVRK. Ctrl+C or preview Q finishes.', flush=True)
            next_status = 0
            try:
                while not stop.is_set() and rclpy.ok():
                    before = time.monotonic_ns()
                    ok, frame = camera.read()
                    after = time.monotonic_ns()
                    if not ok:
                        raise RuntimeError('Camera read failed')
                    if list(frame.shape) != metadata['image_shape']:
                        raise RuntimeError('Camera image shape changed')
                    writer.write(frame)
                    write_row(timestamps, dict(index=frames, read_start_monotonic_ns=before,
                        host_monotonic_ns=after, latest_joint_receive_ns=node.latest_ns))
                    frames += 1
                    if node.latest_ns is not None and started is None:
                        started = time.monotonic()
                    age = None if node.latest_ns is None else (time.monotonic_ns()-node.latest_ns)/1e9
                    status = f'WAITING FOR {args.arm}' if age is None else f'{args.arm} joint age {age:.2f}s'
                    if time.monotonic() >= next_status:
                        print(f'frames={frames} joints={node.count} {status}', flush=True)
                        next_status = time.monotonic() + 5
                    if args.preview:
                        preview = frame.copy()
                        cv2.putText(preview, f'{status} | Q finish', (15,35), 0, .8, (0,255,255), 2)
                        cv2.imshow(f'{args.arm} calibration video', preview)
                        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
                            break
                    if args.duration and started is not None and time.monotonic()-started >= args.duration:
                        break
                state = 'finished'
            finally:
                stop.set()
                thread.join()
    finally:
        stop.set()
        if thread is not None:
            thread.join()
        if writer is not None:
            writer.release()
        if camera is not None:
            camera.release()
        if args.preview:
            cv2.destroyAllWindows()
        if session is not None:
            metadata.update(status=state, frame_count=frames, joint_count=0 if node is None else node.count)
            (session / 'session.json').write_text(json.dumps(metadata, indent=2) + '\n')
            print(f'Saved {frames} frames to {session}', flush=True)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
