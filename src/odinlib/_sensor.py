"""The Odin 1 sensor."""

from __future__ import annotations

import atexit
import importlib
import os
import signal
import threading
import weakref
from types import FrameType, TracebackType

import numpy as np  # noqa: F401  - the native modules build numpy arrays

from ._detect import DetectionError, detect
from ._last_mode import last_mode, remember
from ._versions import (
    FirmwareUnknown,
    OdinError,
    SdkNotInstalled,
    SdkRelease,
    configured_firmware,
    release_by_id,
    select_sdk,
)

_NOT_FOUND = (
    "The Odin did not connect in time. Check that it is powered (it needs some seconds to boot) and on a USB 3.0 "
    "port and cable (`lsusb -d 2207:` should list it), that no other program is using it, and that the udev rule "
    "is installed (see 'USB permission' in the README)."
)
_AFTER_RAW = (
    "The Odin was last used in raw mode. Firmware 0.12.0 cannot run SLAM after that until it is power-cycled: the "
    "SLAM session would deliver no cloud or odometry, and stopping it hangs the device. Power-cycle the Odin and "
    "try again. If your firmware can switch back, pass after_raw=True to start()."
)
_STREAMING = (
    "The Odin is streaming already. Stop the other program that uses it and try again. If there is none, a "
    "program was killed while it was streaming: power-cycle the Odin."
)

# An Odin that is left streaming refuses new connections until it is power-cycled,
# so a session is stopped however the program ends: at a normal exit, after an
# exception or Ctrl-C (atexit), and on SIGTERM and SIGHUP (kill, timeout, systemd, a
# closed terminal), which would otherwise end Python on the spot.
_running: "weakref.WeakSet[OdinSensor]" = weakref.WeakSet()
_stop_at_exit_installed = False


def _stop_running_sensors() -> None:
    for sensor in list(_running):
        try:
            sensor.stop()
        except BaseException:  # noqa: BLE001 - the program is ending, stop the others too
            pass


def _on_termination(signum: int, frame: FrameType | None) -> None:
    """Stop the Odin, then end the program the way the signal does by default."""
    _stop_running_sensors()
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)
    raise SystemExit(128 + signum)      # only reached by process 1 of a container, which ignores it


def _watch_program_end() -> None:
    global _stop_at_exit_installed
    if not _stop_at_exit_installed:
        atexit.register(_stop_running_sensors)
        _stop_at_exit_installed = True
    if threading.current_thread() is threading.main_thread():      # others may not set handlers
        for signum in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(signum) is signal.SIG_DFL:         # the program's own handler stays
                signal.signal(signum, _on_termination)


def _unwatch_program_end() -> None:
    if not _running and threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(signum) is _on_termination:
                signal.signal(signum, signal.SIG_DFL)


class OdinConnectionError(OdinError):
    """The Odin did not connect within the wait time."""


class OdinSessionError(OdinError):
    """A session cannot be started now; the message says why."""


def resolve_release(firmware: str | None = None, sdk: str | None = None) -> tuple[SdkRelease, str]:
    """(SDK release to use, where the choice came from).

    `sdk` names a release directly. Otherwise the firmware decides, taken from
    the argument, $ODINLIB_FIRMWARE, the file `odinlib detect` writes or, if
    none of those is set, asked from the attached device (and remembered).
    """
    if sdk:
        release = release_by_id(sdk)
        if not release.installed:
            raise SdkNotInstalled(f"The Odin SDK {sdk} is not built into this installation.")
        return release, f"sdk argument {sdk}"
    configured = configured_firmware(firmware)
    if configured:
        version, source = configured
        return select_sdk(version), f"firmware {version} ({source})"
    try:
        found = detect(save=True)
    except DetectionError as exc:
        raise FirmwareUnknown(
            f"{exc}\nThe Odin's firmware is not known yet. With the Odin connected run `odinlib detect` once, or "
            f"set ODINLIB_FIRMWARE, e.g. ODINLIB_FIRMWARE=0.12.0."
        ) from exc
    return found.sdk, f"firmware {found.firmware} (detected)"


class OdinSensor:
    """An Odin 1, driven through the Manifold SDK that matches its firmware.

    The SDK is chosen from, in order: `sdk`, `firmware`, $ODINLIB_FIRMWARE, the
    file written by `odinlib detect`, and finally the attached device itself.

        with OdinSensor() as odin:
            print(odin.get_odom())

    Data arrives in the background; every get_* method returns the latest
    frame, or None until the first one arrived. One sensor can run at a time.
    After stop(), start() may be called again.
    """

    def __init__(self, firmware: str | None = None, sdk: str | None = None):
        self.release, self.selected_by = resolve_release(firmware, sdk)
        try:
            native = importlib.import_module("odinlib." + self.release.module)
        except ImportError as exc:
            raise SdkNotInstalled(f"The bridge for Odin SDK {self.release.id} could not be loaded: {exc}") from exc
        self._native = native.OdinSensor()
        self._mode = "slam"

    @property
    def sdk(self) -> str:
        """Id of the Manifold SDK release in use."""
        return self.release.id

    def __repr__(self) -> str:
        return f"OdinSensor(sdk={self.release.id!r}, {self.selected_by}, connected={self.connected()})"

    # ------------------------------------------------------------- connection

    def start(
        self,
        mode: str = "slam",
        wait_s: float = 10.0,
        map_mode: int = 1,
        depth_odr: int | None = None,
        relocalization_map: str | os.PathLike | None = None,
        after_raw: bool = False,
    ) -> bool:
        """Connect and start the data streams. True if the Odin connected; if not, see `problem`.

        mode: "slam" (SLAM cloud, odometry, RGB, IMU) or "raw" (depth and RGB).
        wait_s: how long to wait for the device. Calling start() again waits again.
        map_mode (slam only): 0 odometry only, 1 mapping with loop closure,
        2 relocalization in a saved map.
        depth_odr: depth rate, 0 = 10 Hz (the device's default), 1 = 14.5 Hz, 2 = 29 Hz.
        relocalization_map (slam only): map file to localize in, sets map_mode=2.
        after_raw: start SLAM although the Odin was last used in raw mode. Firmware
        0.12.0 cannot do that without a power cycle, so it is refused otherwise.
        """
        map_file = ""
        if relocalization_map is not None:
            map_file = os.path.abspath(relocalization_map)
            if not os.path.isfile(map_file):
                raise FileNotFoundError(f"no such map file: {map_file}")
            map_mode = 2
        if self not in _running:
            if mode == "slam" and not after_raw and last_mode() == "raw":
                raise OdinSessionError(_AFTER_RAW)
            self._mode = mode
        _running.add(self)
        _watch_program_end()
        try:
            connected = self._native.start(mode, wait_s, map_mode, -1 if depth_odr is None else depth_odr, map_file)
            if connected:
                remember(self._mode)
            return connected
        except (RuntimeError, ValueError) as exc:
            _running.discard(self)
            _unwatch_program_end()
            if isinstance(exc, ValueError):
                raise
            raise OdinSessionError(str(exc)) from exc

    def stop(self) -> None:
        """Stop the streams, release the device and wait until that is done, usually a few seconds. Called
        for you at the end of a `with` block and when the program ends. The first Ctrl-C meanwhile is
        raised once the Odin has stopped; a second one gives up waiting."""
        if self in _running and self._native.connected():
            remember(self._mode)            # it may have connected after start() returned
        self._native.stop()
        _running.discard(self)
        _unwatch_program_end()

    def connected(self) -> bool:
        return self._native.connected()

    @property
    def problem(self) -> str:
        """Why the Odin is not connected, as a sentence, or "" if it is connected."""
        if self._native.connected():
            return ""
        stage, code = self._native.problem()
        if stage == "streaming":
            return _STREAMING
        if stage == "detached":
            return "The Odin was disconnected. Start a new program once it is back."
        if stage:
            return (f"The Odin was found, but connecting failed at step '{stage}' (SDK {self.release.id}, code {code}). "
                    f"Check that its firmware matches (`odinlib detect`), or power-cycle it.")
        return _NOT_FOUND

    def __enter__(self) -> "OdinSensor":
        try:
            connected = self.start()
        except BaseException:
            self.stop()
            raise
        if not connected:
            problem = self.problem
            self.stop()
            raise OdinConnectionError(problem)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 tb: TracebackType | None) -> None:
        self.stop()

    # ------------------------------------------------------------------- data

    def counts(self) -> dict:
        """How many frames of each kind have arrived: rgb, cloud, odom, depth, imu, odom_hf."""
        return self._native.counts()

    def get_rgb(self) -> dict | None:
        """RGB frame: timestamp, width, height, is_jpeg, data (uint8). Not JPEG means NV12."""
        return self._native.get_rgb()

    def get_cloud(self) -> dict | None:
        """SLAM cloud in the world frame (Z up): timestamp, n, xyzrgba (n, 7) int32;
        xyz in 0.1 mm, colour in the low bytes of columns 3 to 5."""
        return self._native.get_cloud()

    def get_odom(self) -> dict | None:
        """SLAM pose (about 10 Hz): timestamp_ns, pos (m), quat_xyzw, lin_vel, ang_vel."""
        return self._native.get_odom()

    def get_odom_hf(self) -> dict | None:
        """Like get_odom() at the IMU rate, or None if the firmware does not publish it."""
        return self._native.get_odom_hf()

    def get_depth(self) -> dict | None:
        """Depth image in raw mode: timestamp, width, height, depth (h, w) in metres."""
        return self._native.get_depth()

    def get_dtof_cloud(self) -> dict | None:
        """Organized depth cloud in raw mode: timestamp, width, height, xyz (h, w, 3) in metres (camera
        frame), confidence (always None: Manifold's header and driver disagree on its layout)."""
        return self._native.get_dtof_cloud()

    def get_imu(self) -> dict | None:
        """IMU sample: timestamp, accel (m/s^2), gyro (rad/s)."""
        return self._native.get_imu()

    def take_imu(self) -> dict:
        """Every IMU sample that arrived since the last call, at the Odin's own rate (about 400 Hz),
        which polling get_imu() cannot keep up with. Arrays of the same length: timestamp (ns, the
        Odin's clock), sequence (the Odin's counter), host_time (s since 1970, when it arrived here),
        accel (n, 3) in m/s², gyro (n, 3) in rad/s; and dropped: samples lost because the last
        30 s were not taken in time. Only one part of a program should take them, e.g. an ImuRecorder."""
        return self._native.take_imu()

    def get_calibration(self) -> dict | None:
        """Camera intrinsics (fx, fy, cx, cy, 3x3) and extrinsics (4x4) from the SDK, or None while it has
        no plausible values. Firmware 0.12.0 never provides them: use get_calib_file()."""
        return self._native.get_calibration()

    # ----------------------------------------------------------------- device

    def get_version(self) -> dict | None:
        """Firmware versions of the connected Odin: kernel, mcu, soc, daemon, slam as (major, minor, patch)."""
        return self._native.get_version()

    def get_calib_file(self, directory: str | os.PathLike) -> str | None:
        """Save the device's calib.yaml (camera intrinsics, lidar-to-camera transform) in this directory.
        Returns its path, or None if the device did not send it."""
        directory = os.fspath(directory)
        if not os.path.isdir(directory):              # the SDK would report success all the same
            raise NotADirectoryError(directory)
        path = os.path.join(directory, "calib.yaml")
        return path if self._native.get_calib_file(directory) and os.path.isfile(path) else None

    def set_custom_parameter(self, name: str, value: int) -> int:
        """Set an integer device parameter. Returns the SDK code (0 = ok)."""
        return self._native.set_custom_parameter(name, value)

    def save_map(self, directory: str | os.PathLike, file_name: str = "map.bin", timeout_ms: int = 0) -> int:
        """Save the SLAM map of a mapping session (map_mode=1) as a file in this directory. Waits until the
        device has made it, up to timeout_ms (0: two minutes). Returns the SDK code (0 = ok)."""
        directory = os.fspath(directory)
        if not os.path.isdir(directory):
            raise NotADirectoryError(directory)
        return self._native.save_map(directory, file_name, timeout_ms)
