# dVRK camera and hand-eye calibration

This repository contains the ROS 2 recording and offline calibration code needed to repeat the dVRK PSM-to-camera hand-eye calibration. It also contains selected calibration results for immediate use on the same physical setup.

## Important camera-device warning

**After restarting or reconnecting the endoscope/capture cards, Linux camera device assignments may change. Never assume that the saved camera port still identifies the same physical eye.**

Before recording, list the stable device paths and verify the live image from each camera:

```bash
ls -l /dev/v4l/by-path/
v4l2-ctl --list-devices
```

Then update `config.yaml` for ROS 2 hand-eye recording and `stereo_camera/record_config.json` for stereo calibration. Run `--check` before collecting data and confirm the physical eye, resolution, frame rate, and orientation. A `/dev/v4l/by-path/...-video-index0` path is preferable to `/dev/videoN`, but USB topology can still change after hardware is moved.

## Use the existing PSM1 calibration

The selected 22-pose PSM1-to-camera-B result is:

```text
calibration/psm1_camera_B/psm1_camera_B.json
calibration/psm1_camera_B/psm1_camera_B_intrinsics.yaml
```

`cam_T_basePSM` maps points from the calibration's PSM base frame into camera B. `basePSM_T_cam` is its inverse. Translation units are metres.

```python
import json
import numpy as np
from pathlib import Path

result = json.loads(Path(
    "calibration/psm1_camera_B/psm1_camera_B.json"
).read_text())
camera_T_base = np.asarray(result["cam_T_basePSM"], dtype=float)
point_camera_m = (camera_T_base @ np.r_[point_base_m, 1.0])[:3]
```

This result is valid only while camera B, the PSM base/setup joints, camera optics, and coordinate conventions remain unchanged. Its marker alignment was cross-validated, but absolute tool-tip accuracy remains unverified. Validate the real tool tip before precision positioning or autonomous use.

Stereo camera intrinsics and the A-to-B transform are under `calibration/stereo_camera/`. That result remains marked provisional pending review and independent validation. Camera A/B are capture labels; verify their physical left/right mapping on the current machine.

## Repeat the PSM hand-eye calibration

Requirements:

- Ubuntu with ROS 2 and a working dVRK installation.
- `/PSM1/measured_js` or `/PSM2/measured_js` publishing the expected six joints.
- The printed cylindrical marker from `assets/green_marker_pattern.pdf`, rigidly attached to the shaft.
- Python packages from `requirements.txt`; `rclpy` and `sensor_msgs` come from ROS.

Check PSM1 and the configured camera without writing data:

```bash
source /opt/ros/humble/setup.bash
python3 scripts/record_image_and_joints_ros2.py --check
```

Record still poses:

```bash
python3 scripts/record_image_and_joints_ros2.py
```

Hold the arm still at each pose and vary shaft yaw, pitch, roll, and insertion. Collect at least 15–20 diverse poses. Images, joints, and session metadata are saved under `data/`.

Continuous recording can target either arm:

```bash
python3 scripts/record_video_and_joints_ros2.py --arm PSM1 --preview
python3 scripts/record_video_and_joints_ros2.py --arm PSM2 --preview
```

Process a still-image session offline:

```bash
MPLBACKEND=Agg python3 scripts/process_psm_session.py \
  data/psm1_recorded_<timestamp> \
  --output outputs/psm1_hand_eye_<timestamp>
```

The output `report.json` is deliberately labeled `candidate_requires_validation`. Inspect its overlays and residuals, then validate on independently recorded poses before deployment.

Processor settings are stored at the repository root:

- `camera_calibration.yaml`: camera B intrinsics.
- `config.yaml`: ROS topic, camera device, capture mode, and detector thresholds.
- `marker.yaml` and `pattern.yaml`: cylindrical-marker definition.

Do not change marker dimensions unless the printed marker or shaft diameter actually changes.

## Repeat the stereo camera calibration

Edit and verify `stereo_camera/record_config.json`, then collect 30–50 checkerboard pairs at varied positions, distances, and tilts:

```bash
python3 stereo_camera/collect.py --check
python3 stereo_camera/collect.py
python3 stereo_camera/solve.py stereo_camera/data/<timestamp>
```

Validate using a separate recording:

```bash
python3 stereo_camera/validate.py stereo_camera/data/<validation_timestamp> \
  --calibration stereo_camera/data/<calibration_timestamp>/calibration/camera_calibration.json
```

The checkerboard is `assets/camera_calibration_pattern.pdf`. Print it without scaling and confirm its configured square size before solving.

## Excluded data

Raw videos, captured images, detector masks, overlays, virtual environments, and the unvalidated PSM2 candidate are intentionally excluded from Git. Archive those large experiment artifacts separately when needed.

## Attribution

The cylindrical-marker and hand-eye implementation is derived from Cartucho's `dvrk_calib_hand_eye` project. See `LICENSE` for the upstream license.
