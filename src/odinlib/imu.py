"""Record every IMU sample of the Odin to a CSV file: `odinlib record-imu`."""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from ._sensor import OdinConnectionError, OdinSensor

#: Columns of the CSV file: the Odin's timestamp (ns), the arrival time here (s since 1970),
#: acceleration (m/s²) and rotation rate (rad/s).
COLUMNS = ("device_ts", "host_time_s", "ax", "ay", "az", "gx", "gy", "gz")


class ImuRecorder:
    """Writes every IMU sample of a running OdinSensor to a CSV file, from a thread of its own.

        with OdinSensor() as odin, ImuRecorder(odin, "imu.csv") as imu:
            time.sleep(60)
        print(imu.written, "samples,", imu.missing, "missing")

    One line per sample, at the Odin's own rate (about 400 Hz), in the columns of COLUMNS.
    For timing use device_ts: the samples arrive here in bursts. `missing` counts the
    samples that the gaps in device_ts show are missing. The recorder takes the samples with
    OdinSensor.take_imu(), so nothing else in the program may call that meanwhile.
    """

    def __init__(self, odin: OdinSensor, path: str | os.PathLike, every: float = 0.1):
        self.path = os.fspath(path)
        self.written = 0
        self.missing = 0
        self._odin = odin
        self._every = every
        self._first: int | None = None            # device_ts of the first sample
        self._last: int | None = None             # ... and of the last
        self._steps: list[int] = []               # the first steps between samples, for the sample period
        self._period: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._file = None

    @property
    def rate(self) -> float:
        """Samples per second, by the Odin's clock."""
        if self._first is None or self._last is None or self._last <= self._first:
            return 0.0
        return (self.written + self.missing - 1) / ((self._last - self._first) / 1e9)

    def start(self) -> "ImuRecorder":
        """Start recording, from now on."""
        self._file = open(self.path, "w", newline="")
        self._file.write(",".join(COLUMNS) + "\n")
        self._odin.take_imu()                     # what came before the start is not recorded
        self._thread = threading.Thread(target=self._run, name="odinlib-imu", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Write what is left and close the file."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
        if self._error is not None:
            error, self._error = self._error, None
            raise error

    def __enter__(self) -> "ImuRecorder":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        try:
            while not self._stop.wait(self._every):
                self._write(self._odin.take_imu())
            self._write(self._odin.take_imu())
        except BaseException as exc:  # noqa: BLE001 - raised again by stop()
            self._error = exc
        finally:
            self._file.close()

    def _write(self, batch: dict) -> None:
        stamps = np.asarray(batch["timestamp"], np.int64)
        if not len(stamps):
            return
        self._count_missing(stamps)
        host, accel, gyro = batch["host_time"], batch["accel"], batch["gyro"]
        self._file.write("".join(
            f"{stamp},{arrived:.6f},{a[0]:.6f},{a[1]:.6f},{a[2]:.6f},{g[0]:.6f},{g[1]:.6f},{g[2]:.6f}\n"
            for stamp, arrived, a, g in zip(stamps.tolist(), host.tolist(), accel.tolist(), gyro.tolist())))
        self._file.flush()
        self.written += len(stamps)

    def _count_missing(self, stamps: np.ndarray) -> None:
        if self._first is None:
            self._first = int(stamps[0])
        steps = np.diff(stamps if self._last is None else np.concatenate([[self._last], stamps]))
        self._last = int(stamps[-1])
        if self._period is None:
            self._steps.extend(int(step) for step in steps if step > 0)
            if len(self._steps) < 50:
                return
            self._period = float(np.median(self._steps))
            steps = np.asarray(self._steps)       # look at those again
        gaps = steps[steps > 1.5 * self._period]
        self.missing += int(np.rint(gaps / self._period).sum()) - len(gaps)


def record_imu(path: str, seconds: float = 0.0) -> ImuRecorder:
    """Connect to the Odin and record its IMU to `path` until Ctrl-C, or for `seconds`."""
    odin = OdinSensor()
    try:
        if not odin.start():
            raise OdinConnectionError(odin.problem)
        print(f"Recording the IMU to {path}. Ctrl-C to stop.", flush=True)
        recorder = ImuRecorder(odin, path).start()
        begin = time.monotonic()
        try:
            while True:
                elapsed = time.monotonic() - begin
                if seconds and elapsed >= seconds:
                    break
                time.sleep(min(1.0, seconds - elapsed) if seconds else 1.0)
                print(f"{time.monotonic() - begin:6.1f} s  {recorder.written} samples  "
                      f"{recorder.rate:.0f} per second  {recorder.missing} missing", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            recorder.stop()
        print(f"Saved {recorder.written} samples to {path} ({recorder.missing} missing).")
        return recorder
    finally:
        odin.stop()
