# What a recording holds

A recording is an [MCAP](https://mcap.dev) file. Every message in it is protobuf, and the
file carries the schema of every message, so an MCAP library decodes it without further
files. This page says what the decoded numbers mean.

It describes firmware `wristcam-v0.1.0` and newer, the ones `examples/clap_sync/clap_sync.py` and
`examples/tactile_processing/tactile_processing.py` read; the
[device record](#the-device-record) says which one wrote a recording. It holds for `left.mcap`,
`right.mcap` and `recording.mcap` alike. A topic starts with the side of the glove that wrote
it; `<side>` below is `left` or `right`.

## Topics

| Topic | Message | Rate | What |
| --- | --- | --- | --- |
| `/<side>/camera/video` | `foxglove.CompressedVideo` | 30 Hz | the wrist camera's video |
| `/<side>/glove-imu/raw` | `glove.GloveImuRaw` | 60 Hz / IMU | raw gyro and accel of the 12 hand and finger IMUs, batched per IMU |
| `/<side>/glove-imu/sflp` | `glove.GloveImuSflp` | 60 Hz / IMU | on-chip orientation and gravity of the 12 hand and finger IMUs, batched per IMU |
| `/<side>/wrist-imu/raw` | `glove.WristRawImu` | 480 Hz | the cuff IMU |
| `/<side>/pressure/image` | `foxglove.RawImage` | 120 Hz | the pressure sensors' grid |
| `/<side>/camera/intrinsics` | `foxglove.CameraCalibration` | once | the wrist camera's intrinsics |
| `/<side>/imu/extrinsics` | `foxglove.FrameTransform` | once | the cuff IMU's pose in the camera |
| `/<side>/calibration/camera_imu` | `glove.CameraImuCalibration` | once | the same, with its time shift |
| `/<side>/calibration/bone_to_imu` | `glove.BoneToImuCalibration` | once | how each finger IMU sits on its bone |
| `/<side>/calibration/gyro_bias` | `glove.GyroBiasCalibration` | once | the gyroscope bias of each finger IMU |
| `/<side>/calibration/cuff` | `glove.CuffCalibration` | once | the markers on the cuff |
| `/<side>/calibration/tactile_gain` | `glove.TactileGainCalibration` | once | per-cell gain factors and measurement resistor of the pressure mat |

The wrist camera and the cuff IMU sit on the same board at the wrist. The finger IMUs and
the pressure sensors are read by a second board on the back of the hand.

A message written once comes at the start of the recording, at log time 0.

## Time

Every message has a log time and a publish time, both in nanoseconds.

- **Log time** counts from the start of the recording on that glove.
- **Publish time** counts from the moment that glove was switched on. It is the log time
  plus a constant. A message written once carries that constant or 0.
- **Stamps inside a message** (`timestamp`, `timestamp_us`, `device_timestamp_s`) repeat the
  log time (or, for batched finger IMU messages, each sample's time in microseconds).
- **Sequence** counts the messages of a topic. It need not start at 0. A gap means that
  messages were lost.

The four sensors of one glove share one clock. What a stamp marks differs:

| Topic | The log time is |
| --- | --- |
| `/<side>/glove-imu/raw`, `/<side>/glove-imu/sflp` | when the first sample in the batch was read. Each sample in the batch has its own `timestamp_us` in microseconds. |
| `/<side>/pressure/image` | when the scan of the grid started. |
| `/<side>/wrist-imu/raw` | when the sample was read from the IMU. |
| `/<side>/camera/video` | the start of the frame: when the camera began to read it out. Its lines are exposed shortly before they are read. |


**Each glove keeps its own time.** It starts its own recording and counts from its own start.
`recording.mcap` orders the two gloves' messages by these log times, as if both had started
at the same instant. To relate left and right, see below.

### Synchronising the two gloves

**With an external camera that sees the cuffs, such as a head camera, use the cuff markers.**
This is the preferred way, and needs no clap: [`examples/sync/sync.py`](../examples/sync/)
matches the turning of each cuff's markers in the video to that cuff's gyroscope. It prints
each glove's offset, and on takes of at least 10 minutes its drift, against the camera's clock.
Apply them to put both gloves and the camera on one clock. See
[what the take needs](../examples/sync/README.md#what-the-take-needs).

**Without one, clap both hands together twice**, cleanly, right after starting both gloves:

- A single clap shows up simultaneously in two modalities on both gloves: a sharp
  spike in the accelerometers and a contact spike on both pressure mats.
- The clap's log time on each glove gives the offset between their clocks,
  `t_left - t_right`, to add to the right glove's times (in Foxglove or in code).
- `uv run examples/clap_sync/clap_sync.py` finds the claps, at least two, prints that offset and writes
  `recording_synced.mcap` with both gloves on one clock.
- After a take longer than 10 minutes, clap twice again: the two sets of claps give the linear drift
  between the claps on the two gloves' clocks.

## Wrist camera: `/<side>/camera/video`

| Field | Meaning |
| --- | --- |
| `timestamp` | the log time |
| `frame_id` | `<side>_cam0`, the frame of the intrinsics |
| `format` | `h265` |
| `data` | one frame: an H.265 access unit in Annex B format |

- The video is 1600 × 1296 pixels, 8-bit 4:2:0.
- A keyframe carries its VPS, SPS and PPS, so decoding can start at any keyframe.
- A recording starts with a keyframe.
- When a frame is lost, the glove drops the frames up to the next keyframe.

## Finger IMUs: `/<side>/glove-imu/raw` and `/<side>/glove-imu/sflp`

Each of the glove's 12 hand and finger IMUs samples at 60 Hz on its own oscillator and
writes small FIFO batches (a few samples per message) stamped on the glove's shared clock. One
message holds `n` samples of a single IMU, identified by `imu_id`.

| Field of `/<side>/glove-imu/raw` | Meaning |
| --- | --- |
| `imu_id` | which IMU (0 to 11, table below) |
| `timestamp_us` | `n` sample timestamps, in microseconds on the glove's clock |
| `gyro` | `3 × n` values: `x`, `y`, `z` angular rate per sample, in degrees per second |
| `accel` | `3 × n` values: `x`, `y`, `z` acceleration per sample, in g |

| Field of `/<side>/glove-imu/sflp` | Meaning |
| --- | --- |
| `imu_id` | which IMU (0 to 11, table below) |
| `timestamp_us` | `n` sample timestamps, in microseconds on the glove's clock |
| `quaternion` | `4 × n` values: `x`, `y`, `z`, `w` orientation per sample |
| `gravity` | `3 × n` values: `x`, `y`, `z` gravity vector estimated per sample, in g |

`imu_id` maps to the hand as follows, on both gloves:

| `imu_id` | Where the IMU sits | `imu_id` | Where the IMU sits |
| --- | --- | --- | --- |
| 0 | back of the hand | 6 | ring finger, proximal phalanx |
| 1 | thumb, metacarpal | 7 | ring finger, middle phalanx |
| 2 | middle finger, proximal phalanx | 8 | index finger, proximal phalanx |
| 3 | middle finger, middle phalanx | 9 | index finger, middle phalanx |
| 4 | little finger, proximal phalanx | 10 | thumb, proximal phalanx |
| 5 | little finger, middle phalanx | 11 | thumb, distal phalanx |

![The right hand seen from the back, with each imu_id on its bone](../assets/finger-imus.svg)

The fingertips carry no IMU. The figure shows the bone each IMU sits on, not its exact place
along that bone.

- **Orientation:** the quaternion turns a vector from the IMU's own axes into a reference
  frame whose z axis points up. The IMU computes it on-chip from its gyroscope and
  accelerometer, without a magnetometer. So the heading of that frame is arbitrary, differs
  from IMU to IMU, and drifts over minutes. Tilt against gravity does not drift.
- **`w`:** the IMU sends `x`, `y` and `z` only. `w` is computed from them and is never
  negative. Where `w` is close to 0 the quaternion is at its least precise; `gravity` gives
  the tilt at full precision.
- **Axes:** `accel`, `gyro` and `gravity` are in each IMU's own axes. The
  [bone calibration](#finger-imus-on-their-bones-sidecalibrationbone_to_imu) turns them
  into the bone's.
- **Range:** the accelerometers measure up to ±2 g, the gyroscopes up to ±2000 degrees per
  second. An IMU at rest reads 1 g on the axis that points up.
- **Bias:** `gyro` is the raw reading, with the gyroscope's bias in it. The
  [bias calibration](#gyroscope-bias-of-the-finger-imus-sidecalibrationgyro_bias) holds that
  bias.
- **A failed IMU:** an IMU that stops working writes no further messages for its `imu_id`.

## Cuff IMU: `/<side>/wrist-imu/raw`

| Field | Meaning |
| --- | --- |
| `accel` | acceleration `x`, `y`, `z`, in g |
| `gyro` | angular rate `x`, `y`, `z`, in degrees per second |
| `euler` | empty or NaN: the glove computes no orientation for this IMU |
| `device_timestamp_s` | the log time, in seconds |
| `frame_id` | a counter of the samples. It need not start at 0. |

- The values are in the IMU's own axes. The
  [extrinsics](#cuff-imu-in-the-camera-sideimuextrinsics-and-sidecalibrationcamera_imu)
  place those axes in the wrist camera.
- The accelerometer measures up to ±8 g, the gyroscope up to ±2000 degrees per second.
- `gyro` is the raw reading, with the gyroscope's bias in it.

## Pressure: `/<side>/pressure/image`

| Field | Meaning |
| --- | --- |
| `timestamp` | the log time |
| `frame_id` | `<side>_pressure_mat` |
| `width`, `height` | the grid's columns and rows: 16 and 16 |
| `encoding` | `mono8` or `mono16`, depending on the glove's sensor mat |
| `step` | the bytes of one row: 16 for `mono8`, 32 for `mono16` |
| `data` | the cells, row by row |

- A cell is one byte with `mono8`, and two bytes with the low byte first with `mono16`.
- A value is the sensor's raw reading, with the cell's resting level in it.
- **The grid is in the order of the mat's wires, not of the hand.** A row is one wire the
  mat drives, a column one wire it reads. Neighbouring cells need not be neighbours on the
  hand, and some cells have no sensor.

![The right glove's pressure sensors on the hand and in the grid](../assets/tactile-v3.svg)

The figure shows a mat of version 3, the `tactile_version` of the
[device record](#the-device-record). 221 of its 256 cells have a sensor: 9 on each fingertip,
one on each finger pad and 171 on the palm. The left glove's grid is the right glove's turned
by 180°.

`april_glove.tactile.taxel_map.taxels(side, version)`, installed with the kit, lists a mat's sensors:
for each its cell in the grid, its region (`tip`, `pad` or `palm`), its finger and where it is
drawn on the hand. [`examples/tactile_processing/tactile_processing.py`](../examples/tactile_processing/tactile_processing.py) draws the
pressure with it, and for `mono16` recordings uses the
[tactile gain calibration](#pressure-mat-sidecalibrationtactile_gain) to convert raw counts to
pascals.

## Calibrations

Each glove carries the calibrations it got when it was built, and writes them into every
recording. The `glove.*` messages start with the same fields:

| Field | Meaning |
| --- | --- |
| `present` | `false` when the glove holds no such calibration. The other fields but `hand` (and `device_id`, where present) are then empty. |
| `hand` | `left` or `right` |
| `device_id` | the glove's identifier, as in the [device record](#the-device-record) (not present on `GyroBiasCalibration` and `TactileGainCalibration`) |

Fields whose name ends in `_id` name a calibration run. They identify a calibration and
are not needed to use it.

A glove without a camera calibration writes neither `/<side>/camera/intrinsics` nor
`/<side>/imu/extrinsics`.

### Wrist camera: `/<side>/camera/intrinsics`

| Field | Meaning |
| --- | --- |
| `timestamp` | not set |
| `frame_id` | `<side>_cam0` |
| `width`, `height` | the image the calibration holds for, in pixels |
| `distortion_model` | `kannala_brandt` (a fisheye model) or `plumb_bob` |
| `D` | the distortion coefficients: `k1` to `k4` for `kannala_brandt`; `k1`, `k2`, `p1`, `p2`, `k3` for `plumb_bob` |
| `K` | the 3 × 3 camera matrix, row by row, in pixels: `fx 0 cx / 0 fy cy / 0 0 1` |
| `R` | the identity |
| `P` | `K` with a fourth column of zeros |

The camera frame has x to the right of the image, y down and z along the view.

### Cuff IMU in the camera: `/<side>/imu/extrinsics` and `/<side>/calibration/camera_imu`

Both describe where the cuff IMU sits in the wrist camera. The transform takes a point in
the IMU's axes to the camera frame.

| Field of `/<side>/imu/extrinsics` | Meaning |
| --- | --- |
| `timestamp` | not set |
| `parent_frame_id` | `<side>_cam0` |
| `child_frame_id` | `<side>_imu0` |
| `translation` | the IMU's position in the camera frame, in metres |
| `rotation` | the IMU's orientation in the camera frame, as `x`, `y`, `z`, `w` |

| Field of `/<side>/calibration/camera_imu` | Meaning |
| --- | --- |
| `T_cam_imu` | the same transform as 12 values: the top three rows of the 4 × 4 matrix, row by row, in metres |
| `timeshift_cam_imu` | seconds to add to a time of the camera to get the time of the IMU: `t_imu = t_cam + shift` |
| `reprojection_px`, `gyro_residual`, `accel_residual` | how well the calibration fitted. NaN where it was not recorded. |
| `gravity_mps2` | the strength of gravity the calibration used, in m/s² |
| `calibration_id`, `version_id` | identifiers |

### Finger IMUs on their bones: `/<side>/calibration/bone_to_imu`

| Field | Meaning |
| --- | --- |
| `num_imus` | 12 |
| `matrices` | 12 rotation matrices of 3 × 3, each row by row, in the order of the finger IMUs |
| `version` | the version of this message's layout |
| `version_id`, `gyro_version_id` | identifiers of the bone calibration and of the gyroscope bias the IMUs start from |

- A matrix `M` takes a vector from its IMU's axes to the axes of the bone the IMU sits on:
  `v_bone = M · v_imu`.
- With `R(q)` the rotation of that IMU's quaternion, the bone's orientation in the IMU's
  reference frame is `R(q) · Mᵀ`.
- The bone axes are those of the MANO hand model's joints: with every bone at the identity,
  the hand is MANO's flat hand.
- The matrices describe the glove as it was built. How it sits on a hand differs a little
  every time it is put on.

### Gyroscope bias of the finger IMUs: `/<side>/calibration/gyro_bias`

| Field | Meaning |
| --- | --- |
| `num_imus` | 12 |
| `bias_dps` | 36 values: `x`, `y`, `z` per IMU, in the order of the finger IMUs, in degrees per second |

- A bias is what its IMU's gyroscope read at rest when the glove was calibrated, in the
  IMU's own axes. Subtracting it from `gyro` gives the angular rate.
- Each IMU starts its on-chip orientation from this bias, so `quaternion` and `gravity`
  already take it into account.

### Cuff markers: `/<side>/calibration/cuff`

It gives the corners of the markers on the cuff, measured on this cuff.

| Field | Meaning |
| --- | --- |
| `tag_family` | the markers' family: `custom aruco 3x3` or `tag36h11` |
| `tag_size_m` | a marker's edge, in metres |
| `markers` | per marker its `id` and `corners_m` |
| `corners_m` | 12 values: `x`, `y`, `z` of the four corners in metres, in the order top left, top right, bottom right, bottom left as seen from outside the cuff |
| `reproj_rms_px` | how well the measurement fitted, in pixels |
| `calibration_id`, `camera_calibration_id`, `version_id` | identifiers |

The corners are in the cuff's frame. Its origin lies on the axis of the ring, in the middle
of the band, and its y axis runs along the forearm toward the hand.

### Pressure mat: `/<side>/calibration/tactile_gain`

Per-cell sensitivity calibration of the glove's pressure sensor mat.

| Field | Meaning |
| --- | --- |
| `version` | the version of this message's layout |
| `width`, `height` | the grid's columns and rows: 16 and 16 |
| `measurement_resistor_ohms` | the series measurement resistor used to read the mat, in ohms |
| `factors` | `height × width` multiplicative gain factors, row by row |

- `factors` is stored in the **left glove's grid order** regardless of `hand`. For a right glove,
  rotate the `16 × 16` grid by 180° (`factors[::-1, ::-1]`) to match `/right/pressure/image`.
- Multiplying a cell's conductance by its factor puts it on the glove's reference sensitivity
  before converting to pascals (see `read_tactile_calibrations` in
  `src/april_glove_devkit/recording.py` and `april_glove.tactile.pressure.PressureProcessor`).

## The device record

Each glove writes one MCAP metadata record, `device_<side>`. All its values are text.

| Key | Meaning |
| --- | --- |
| `device_id` | the glove's identifier: 16 hexadecimal characters |
| `hardware_version` | the version of the glove's hardware |
| `tactile_version` | the version of the glove's pressure sensor mat. Missing when the glove did not learn it. |
| `sd_card_id` | the SD card it recorded on: manufacturer, vendor, name, revision and serial number, separated by colons |
| `firmware_version` | the version of the firmware that wrote the recording |
