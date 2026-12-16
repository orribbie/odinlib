# odinlib

Python driver for the [Manifold Odin 1](https://github.com/manifoldsdk/odin_ros_driver)
LiDAR + camera SLAM sensor, without ROS.

<p align="center">
  <img src="docs/odinlib-drive-loop.webp" width="640" alt="A coloured map seen from above, growing while an Odin 1 is driven through a building"><br>
  <em>A map from the Odin's pose and coloured clouds, on a drive through a building. In blue: its path and field of view. <a href="https://github.com/orribbie/odinlib/raw/main/docs/odinlib-drive-loop.mp4">MP4</a></em>
</p>

Manifold's SDK is a closed library, and each SDK release works with a certain
range of Odin firmware. odinlib builds its bridge against several SDK releases
in one install and uses the one that fits **your** device's firmware:

| Odin firmware | Odin SDK release used |
|---|---|
| 0.10.0 up to 0.12.0 | 0.10.5 |
| 0.12.0 up to 0.13.0 | 0.12.0 |
| 0.13.0 up to 0.14.0 | 0.14.0 |
| 0.14.0 and newer | 0.14.5 |

("up to" excludes that version.) You can read your firmware with `odinlib
detect`, described below.

> **Status: 0.1.2, early.** Checked on Linux aarch64 (a Jetson) with one Odin 1,
> on firmware 0.12.0 (SDK 0.12.0) and 0.14.1 (SDK 0.14.5):
> - `odinlib detect`; on 0.12.0 each of the four SDK releases reads the firmware
> - SLAM mode: RGB, cloud and odometry at 10 Hz, IMU and high-rate odometry at
>   400 Hz, several sessions in one program
> - stopping with `stop()`, Ctrl-C and SIGTERM, and at the end of a program
> - on 0.14.1: recording the IMU, 24,057 samples in 60 s (401 per second) with
>   none missing, and the browser view
> - on 0.12.0: raw mode (depth and the organized depth cloud, in metres),
>   `depth_odr=1` (14.5 Hz), and saving the map and the calibration file
>
> Not checked: SDK 0.10.5 and 0.14.0 with the firmware they are for,
> relocalization, `depth_odr=2`, and x86-64. Reports are welcome.

## Install

Linux on aarch64 (for example an NVIDIA Jetson) or x86-64, Python 3.9+, a C++17
compiler, and libusb:

```bash
sudo apt-get install -y build-essential libusb-1.0-0-dev git
pip install git+https://github.com/orribbie/odinlib.git
```

The build downloads the headers and library of each SDK release (about 2 MB
altogether) from Manifold's public repository, at a pinned commit and checksum,
and compiles for less than a minute. Later builds reuse the copy in
`~/.cache/odinlib/sdk`.

To build only some releases, list them, for example for an Odin on 0.12.x:

```bash
ODINLIB_SDKS="0.12.0" pip install git+https://github.com/orribbie/odinlib.git
```

### USB permission (once)

The Odin is a USB device; to use it without root, add this udev rule and replug
the Odin:

```bash
echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="2207", MODE="0666"' | sudo tee /etc/udev/rules.d/99-odin.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Use a USB 3.0 port and cable (`lsusb -d 2207:` should list the Odin).

## Tell odinlib your firmware

The first time, connect the Odin and run:

```bash
odinlib detect
```

It reads the device's firmware (nothing is streamed and the sensor is not
started) and remembers it, so that `OdinSensor()` uses the right SDK from then
on. Close other programs that use the Odin first, and run it again after a
firmware update. `odinlib info` shows what is installed and which SDK would be
used.

You can also set the firmware yourself, for example on a machine where the
Odin is not connected while you configure it:

```bash
export ODINLIB_FIRMWARE=0.12.0        # or OdinSensor(firmware="0.12.0")
```

With none of these, the first `OdinSensor()` detects the firmware by itself.
`OdinSensor(sdk="0.12.0")` picks an SDK release directly.

## See it in the browser

```bash
pip install viser pillow
odinlib view
```

Open http://localhost:8080, or `http://<address of that computer>:8080` on
another one. The view builds a coloured voxel map from the clouds, removes what
has moved from it, and shows the Odin's pose and path, the camera image and the
rate of every stream. It also says what is missing, for example when no cloud
arrives because the sensor is covered. Ctrl-C stops it.

| Control | |
|---|---|
| Cloud display | the accumulated map, or only the latest frame |
| Max range, Min hits | leave out far points; frames that must hit a voxel before it appears |
| Dynamic removal | take out voxels that the sensor now sees through |
| Trail decay TTL | take out new voxels that are not seen again in this time, such as the trail of a passing person |
| Show dynamic clearing | flash what is taken out in red |
| Appearance | point shape (square, circle, rounded, diamond, sparkle), point size, flat or gradient shading, path and camera on or off |
| Reset map, Look at the Odin | |
| Save | the map as a PLY file, the Odin's own map (.bin) to localize in later, or every IMU sample as CSV (see below) |

`odinlib view --help` lists the options, for example `--voxel 0.05` for a coarser
map, `--relocalization-map FILE`, or `--host 127.0.0.1` to keep the view (and the
camera image) on this computer.

In your own program:

```python
from odinlib import OdinSensor
from odinlib.viewer import OdinViewer

with OdinSensor() as odin:
    OdinViewer(odin, voxel=0.05, point_shape="circle").run()
```

The map is also there on its own, without viser: `odinlib.voxel_map.VoxelMap`
with `update()`, `carve()`, `decay()` and `points()`.

## Record the IMU

```bash
odinlib record-imu -o imu.csv -d 60     # 60 s; without -d until Ctrl-C
```

Every sample is written, at the Odin's own rate: 401 per second on firmware
0.14.1, with none missing (polling `get_imu()` loses about 2%). One line per
sample, about 2 MB a minute:

| Column | |
|---|---|
| `device_ts` | the Odin's timestamp, in ns. Use this for timing: samples arrive here in bursts |
| `host_time_s` | when it arrived here, in s since 1970 |
| `ax`, `ay`, `az` | acceleration, m/s² |
| `gx`, `gy`, `gz` | rotation rate, rad/s |

The browser view has the same under Save: **Record IMU (CSV)**. In a program:

```python
import time
from odinlib import ImuRecorder, OdinSensor

with OdinSensor() as odin, ImuRecorder(odin, "imu.csv") as imu:
    time.sleep(60)                        # record while the program does other things
print(imu.written, "samples,", imu.missing, "missing")
```

`ImuRecorder` counts as missing the samples that gaps in `device_ts` show. To
handle the samples yourself, call `odin.take_imu()` every so often: it returns
every sample since the last call (up to 30 s of them) as arrays. Only one part
of a program should do that.

## Use

```python
from odinlib import OdinSensor

with OdinSensor() as odin:                 # connects and starts streaming
    while True:
        pose = odin.get_odom()             # None until the first frame arrives
        if pose:
            print(pose["pos"], pose["quat_xyzw"])
```

Data arrives in the background. Each `get_*` method returns the latest frame
as a dictionary (numpy arrays inside) or `None` if none has arrived yet.

| Method | Returns |
|---|---|
| `start(...)` | connect and start the streams; returns whether it connected. `with OdinSensor()` does this for you. Options below |
| `stop()` | stop the streams and release the device |
| `connected()`, `problem` | whether the Odin is connected, and if not, why (a sentence) |
| `get_odom()` | SLAM pose, about 10 Hz: `pos` (m), `quat_xyzw`, `lin_vel`, `ang_vel`, `timestamp_ns` |
| `get_odom_hf()` | the same at the IMU rate, if the firmware publishes it |
| `get_cloud()` | SLAM cloud, world frame, Z up: `xyzrgba` (n, 7) int32, xyz in 0.1 mm |
| `get_rgb()` | camera image: `data` (uint8, NV12 or JPEG, see `is_jpeg`), `width`, `height` |
| `take_imu()` | every IMU sample since the last call, at the Odin's rate (about 400 Hz), which polling `get_imu()` cannot keep up with |
| `get_imu()` | `accel` (m/s²), `gyro` (rad/s) |
| `get_depth()`, `get_dtof_cloud()` | raw mode: depth image in metres, and organized depth cloud `xyz` (h, w, 3) in metres, camera frame. Unfiltered: weak and very near returns are included. The confidence and intensity images are not decoded, because Manifold's header and driver disagree about them |
| `get_calib_file(directory)` | saves the device's `calib.yaml` (camera intrinsics, lidar-to-camera transform) there and returns its path |
| `get_calibration()` | intrinsics and extrinsics from the SDK's own call; firmware 0.12.0 does not provide them, use `get_calib_file()` |
| `get_version()` | firmware versions of the connected Odin |
| `counts()` | how many frames of each kind have arrived |
| `set_custom_parameter(name, value)` | set a device parameter |
| `save_map(directory, file_name)` | save the SLAM map of a mapping session as a file |

| Option of `start()` | |
|---|---|
| `mode="slam"` | or `"raw"` for depth |
| `wait_s=10` | how long to wait for the device, in seconds |
| `map_mode=1` | 0 odometry only, 1 mapping with loop closure, 2 relocalization |
| `relocalization_map=None` | a saved map to localize in (sets `map_mode=2`) |
| `depth_odr=None` | depth rate: 0 = 10 Hz (the device's default), 1 = 14.5 Hz, 2 = 29 Hz |

Helpers turn frames (once they have arrived) into ready-to-use arrays:

```python
from odinlib import cloud_to_points, decode_image, pose_to_matrix

xyz, rgb = cloud_to_points(odin.get_cloud())   # metres (n, 3), colours (n, 3) uint8
matrix = pose_to_matrix(odin.get_odom())       # 4x4 pose of the sensor, metres
image = decode_image(odin.get_rgb())           # (h, w, 3) RGB; needs Pillow: pip install pillow
```

The map frame of the pose and the SLAM cloud is the Odin's own: Z up.
`examples/print_pose.py` prints the pose and the frame rates; `examples/record_imu.py`
records the IMU.

For depth, or to handle a failed connection yourself, call `start()`:

```python
odin = OdinSensor()
if not odin.start(mode="raw"):
    raise SystemExit(odin.problem)
try:
    ...                                    # odin.get_depth(), odin.get_dtof_cloud()
finally:
    odin.stop()
```

### Ending a program

An Odin that is left streaming refuses new connections until it is
power-cycled, so it must be stopped before a program ends. odinlib does that
when you call `stop()` or leave the `with` block, when the program ends (also
with an exception or Ctrl-C), and on SIGTERM and SIGHUP (`kill`, `timeout`,
`systemctl stop`, a closed terminal) unless your program handles those itself.
Stopping takes a few seconds. A Ctrl-C meanwhile is raised once the Odin has
stopped; only a second one gives up waiting.

It cannot do so after `kill -9`, a crash or `os._exit()`. If the Odin then
refuses to connect, power-cycle it.

### Raw mode and SLAM

After a raw-mode session, firmware 0.12.0 cannot run SLAM until it is
power-cycled: a SLAM session would connect but deliver no cloud and no odometry,
and stopping it hangs the device. odinlib remembers the mode the Odin was last
used in since it was plugged in, and raises `OdinSessionError` instead. The
other way round, from SLAM to raw mode, works.

Other firmware has not been tested. `start(after_raw=True)` tries it anyway.

## Good to know

- One program at a time can use the Odin, and one `OdinSensor` at a time in a
  program. After `stop()`, `start()` may be called again.
- Call `start()` from the main thread if you can: Python only lets the main
  thread install the SIGTERM and SIGHUP handling described above.
- A forked child process cannot use the Odin of its parent. With
  `multiprocessing`, open the Odin in the process that reads it, or use the
  "spawn" start method.
- If the Odin is unplugged, `connected()` turns False and `problem` says so.
- A covered sensor delivers no cloud, while the pose and the IMU keep coming.
- The SDK prints log lines to the terminal. `Unknown stream type: 7` (its
  reaction to the request for high-rate odometry, which is delivered anyway)
  and the `SCHED_FIFO` warnings (it is not running as root) are harmless.

## Errors

All of them derive from `odinlib.OdinError` and say what to do.

| Error | Meaning |
|---|---|
| `FirmwareUnknown` | the firmware is not configured and no Odin answered: run `odinlib detect` or set `ODINLIB_FIRMWARE` |
| `DetectionError` | the firmware could not be read (device missing, busy, or it did not answer) |
| `SdkNotInstalled` | the SDK release for this firmware was left out with `ODINLIB_SDKS` |
| `UnsupportedFirmware` | the firmware is older than the oldest supported one |
| `OdinConnectionError` | the Odin did not connect when entering `with OdinSensor()` |
| `OdinSessionError` | a session cannot be started now: SLAM after raw mode (see above), another sensor is running, or the previous session did not stop |

## How it works

- `cpp/odin_bridge.hpp` wraps Manifold's SDK with pybind11. Data callbacks run
  on SDK threads and only copy into C++ buffers; the Python getters copy out,
  so the sensor never waits for Python.
- CMake compiles that bridge once per SDK release into its own extension module
  (`_sdk_0_12_0`, ...), each linked to that release's library with its symbols
  hidden. Their types are module-local, so several can live in one process.
- `src/odinlib/sdk_manifest.json` lists the releases: the commit and checksums
  of Manifold's files, and the minimum firmware. Manifold's README and changelog
  disagree for some releases; where they do, the stricter number is used.
- The firmware check runs in a separate process, because the SDK is closed code
  that may hang or crash on a firmware it does not know.

## Development

```bash
git clone https://github.com/orribbie/odinlib.git && cd odinlib
pip install -e ".[test]" --no-build-isolation   # or: pip install ".[test]"
pytest
```

The tests run without a device. `tests/test_bridge_mock.py` compiles the bridge
with a mock of Manifold's SDK and checks every way a session can end.
`ODINLIB_HARDWARE=1 pytest tests/test_hardware.py -s` checks a real Odin.

## License

odinlib is MIT licensed, see [LICENSE](LICENSE). Manifold's SDK has its own
license and is not part of this repository; see [THIRD_PARTY.md](THIRD_PARTY.md).
