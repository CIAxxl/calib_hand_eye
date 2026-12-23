#!/usr/bin/env python3
"""Record fixed-left-camera images and PSM1 joints using ROS 2 and V4L2."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState


PACKAGE = Path(__file__).resolve().parent.parent
EXPECTED_JOINTS = ["yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw"]


class JointListener(Node):
    def __init__(self, topic: str) -> None:
        super().__init__("dvrk_hand_eye_psm1_recorder")
        self.latest = None
        self.received_ns = None
        self.create_subscription(JointState, topic, self._on_joint, qos_profile_sensor_data)

    def _on_joint(self, message: JointState) -> None:
        if list(message.name) != EXPECTED_JOINTS or len(message.position) != 6:
            self.get_logger().error(
                f"Unexpected PSM joint layout: names={list(message.name)}, positions={len(message.position)}"
            )
            return
        if not all(float("-inf") < float(value) < float("inf") for value in message.position):
            self.get_logger().error("PSM joint message contains a non-finite value")
            return
        self.latest = [float(value) for value in message.position]
        self.received_ns = time.monotonic_ns()


def open_camera(config: dict):
    camera = cv2.VideoCapture(config["camera_device"], cv2.CAP_V4L2)
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*config["camera_fourcc"]))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config["camera_width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config["camera_height"])
    camera.set(cv2.CAP_PROP_FPS, config["camera_fps"])
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open left camera: {config['camera_device']}")
    actual = {
        "width": int(camera.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(camera.get(cv2.CAP_PROP_FPS)),
        "fourcc": "".join(chr((int(camera.get(cv2.CAP_PROP_FOURCC)) >> 8 * i) & 0xFF) for i in range(4)),
    }
    expected = (config["camera_width"], config["camera_height"], config["camera_fps"], config["camera_fourcc"])
    observed = (actual["width"], actual["height"], round(actual["fps"]), actual["fourcc"])
    if observed != expected:
        camera.release()
        raise RuntimeError(f"Camera negotiated {observed}, expected {expected}")
    return camera, actual


def wait_ready(node: JointListener, camera, timeout: float = 8.0):
    deadline = time.monotonic() + timeout
    frame = None
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.02)
        ok, candidate = camera.read()
        if ok:
            frame = candidate
        if frame is not None and node.latest is not None:
            return frame
    raise RuntimeError("Timed out waiting for both the left camera and /PSM1/measured_js")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify inputs without creating files")
    args = parser.parse_args()
    config = yaml.safe_load((PACKAGE / "config.yaml").read_text())["ros2"]
    rclpy.init()
    node = JointListener(config["measured_js"])
    camera = None
    try:
        camera, camera_info = open_camera(config)
        if args.check:
            frame = wait_ready(node, camera)
        else:
            # Show the camera even if measured_js is event-driven and the arm
            # has not produced a fresh sample while perfectly stationary.
            deadline = time.monotonic() + 5.0
            frame = None
            while time.monotonic() < deadline and frame is None:
                rclpy.spin_once(node, timeout_sec=0.001)
                ok, candidate = camera.read()
                if ok:
                    frame = candidate
            if frame is None:
                raise RuntimeError("Timed out waiting for the left camera")
        status = {
            "camera": camera_info,
            "image_shape": list(frame.shape),
            "joint_topic": config["measured_js"],
            "joint_names": EXPECTED_JOINTS,
            "joint_positions_at_start": node.latest,
        }
        if args.check:
            print(json.dumps(status, indent=2))
            return 0

        session = PACKAGE / "data" / f"psm1_recorded_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        images = session / "cam_recorded"
        images.mkdir(parents=True, exist_ok=False)
        (session / "session.json").write_text(json.dumps(status, indent=2) + "\n")
        records = {}
        counter = 0
        window = "PSM1 hand-eye: ENTER save | Q finish"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 720)
        print(f"SESSION {session}", flush=True)
        print(
            "Hold PSM1 still. ENTER saves the current image and six measured joints; Q finishes.",
            flush=True,
        )
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.001)
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Left camera frame read failed")
            preview = frame.copy()
            cv2.putText(preview, f"PSM1 poses saved: {counter}", (15, 35), 0, 0.85, (0, 255, 255), 2)
            instruction = (
                "Hold still, then ENTER | Q finish"
                if node.latest is not None
                else "Waiting for PSM1 joint update: move the arm slightly"
            )
            cv2.putText(preview, instruction, (15, 70), 0, 0.7, (0, 255, 255), 2)
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            # WND_PROP_VISIBLE is unreliable with some OpenCV/X11 backends and
            # previously caused an immediate exit even though imshow succeeded.
            if key in (ord("q"), 27):
                break
            if key not in (10, 13):
                continue
            if node.latest is None or node.received_ns is None or time.monotonic_ns() - node.received_ns > 500_000_000:
                print("Skipped: PSM1 joint sample is missing or stale")
                continue
            label = f"{counter:04d}"
            image_path = images / f"{label}.png"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError(f"Could not save {image_path}")
            records[label] = {"PSM": {"joints": list(node.latest)}}
            (session / "joint_recorded.yaml").write_text(yaml.safe_dump(records, sort_keys=True))
            counter += 1
            print(f"recorded PSM1 pose {label}", flush=True)
        print(f"Finished: {counter} poses in {session}", flush=True)
        return 0
    finally:
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
