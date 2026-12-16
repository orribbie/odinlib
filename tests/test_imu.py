"""Recording every IMU sample."""

import csv
import io
import signal
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import odinlib
from odinlib.imu import COLUMNS, ImuRecorder

PERIOD = 2_500_000      # ns, 400 Hz


class Source:
    """Hands out IMU samples in batches, like OdinSensor.take_imu()."""

    def __init__(self, stamps, batch=37, before=0):
        self.stamps = np.asarray(stamps, np.int64)
        self.batch = batch
        self.at = 0
        self.before = before                    # samples there before the recording starts
        self.lock = threading.Lock()

    def take_imu(self):
        with self.lock:
            if self.before is not None:         # the call that starts a recording
                part, self.at, self.before = self.stamps[:self.before], self.before, None
            else:
                part = self.stamps[self.at:self.at + self.batch]
                self.at += len(part)
        n = len(part)
        rng = np.random.default_rng(n)
        return {"timestamp": part.astype(np.uint64), "sequence": np.zeros(n, np.uint64),
                "host_time": 1.7e9 + part / 1e9, "accel": rng.normal(0, 1, (n, 3)).astype(np.float32),
                "gyro": rng.normal(0, 0.1, (n, 3)).astype(np.float32), "dropped": 0}


def record(stamps, tmp_path, **options):
    source = Source(stamps, **options)
    recorder = ImuRecorder(source, tmp_path / "imu.csv", every=0.001)
    with recorder:
        while source.at < len(source.stamps):
            time.sleep(0.005)
    return recorder, list(csv.reader(open(tmp_path / "imu.csv")))


def test_every_sample_is_written(tmp_path):
    stamps = 1_700_000_000_000_000_000 + np.arange(4000) * PERIOD
    recorder, rows = record(stamps, tmp_path)
    assert rows[0] == list(COLUMNS) == ["device_ts", "host_time_s", "ax", "ay", "az", "gx", "gy", "gz"]
    assert [int(row[0]) for row in rows[1:]] == stamps.tolist()           # all of them, in order, exactly
    assert recorder.written == 4000 and recorder.missing == 0
    assert abs(recorder.rate - 400) < 0.01
    assert all(len(row) == 8 for row in rows)


@pytest.mark.parametrize("gone", [[], [100], [7, 8, 9], [2000, 2001, 3500, 3999 - 1]])
def test_gaps_are_counted(tmp_path, gone):
    stamps = np.delete(1_700_000_000_000_000_000 + np.arange(4000) * PERIOD, gone)
    recorder, rows = record(stamps, tmp_path, batch=53)
    assert recorder.written == len(stamps) == len(rows) - 1
    assert recorder.missing == len(gone)


def test_gap_at_the_start_is_counted(tmp_path):
    stamps = np.delete(1_700_000_000_000_000_000 + np.arange(1000) * PERIOD, [3, 4])
    recorder, _ = record(stamps, tmp_path, batch=10)
    assert recorder.missing == 2


def test_other_rates(tmp_path):
    stamps = np.delete(np.arange(3000) * 5_000_000, [1500])            # 200 Hz
    recorder, _ = record(stamps, tmp_path)
    assert recorder.missing == 1 and abs(recorder.rate - 200) < 0.01


def test_recording_starts_now(tmp_path):
    source = Source(np.arange(500) * PERIOD, batch=100, before=100)
    with ImuRecorder(source, tmp_path / "imu.csv", every=0.001) as recorder:     # what came before is left out
        while source.at < 500:
            time.sleep(0.005)
    assert recorder.written == 400 and recorder.missing == 0


def test_errors_reach_the_program(tmp_path):
    class Broken:
        calls = 0

        def take_imu(self):
            Broken.calls += 1
            if Broken.calls > 1:
                raise RuntimeError("bridge gone")
            return Source([], before=0).take_imu()

    recorder = ImuRecorder(Broken(), tmp_path / "imu.csv", every=0.001).start()
    time.sleep(0.05)
    with pytest.raises(RuntimeError, match="bridge gone"):
        recorder.stop()


def test_exported():
    assert odinlib.ImuRecorder is ImuRecorder and "ImuRecorder" in odinlib.__all__


# ------------------------------------------------------------- with the bridge

pytest.importorskip("pybind11")
from test_bridge_mock import mock_module, program  # noqa: E402,F401


def test_bridge_keeps_every_sample(program):
    run = program("""
        import numpy as np
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        s.take_imu(); time.sleep(0.5)
        first = s.take_imu(); time.sleep(0.3); second = s.take_imu()
        sequence = np.concatenate([first["sequence"], second["sequence"]]).astype(np.int64)
        assert len(first["timestamp"]) > 100 and np.all(np.diff(sequence) == 1), np.diff(sequence)
        assert np.all(np.diff(np.concatenate([first["timestamp"], second["timestamp"]]).astype(np.int64)) == 2_500_000)
        assert first["accel"].shape == (len(sequence) - len(second["sequence"]), 3) and first["accel"].dtype == np.float32
        assert np.allclose(first["accel"][:, 2], 9.81) and first["gyro"].shape[1] == 3
        assert np.all(np.diff(first["host_time"]) >= 0) and abs(first["host_time"][-1] - time.time()) < 5
        assert first["dropped"] == 0 and s.counts()["imu"] >= len(sequence)
        empty = s.take_imu()
        assert len(empty["timestamp"]) < 50 and empty["accel"].shape[1] == 3
        s.stop(); print("OK")
    """).wait()
    assert run.code == 0 and "OK" in run.out, run.err


def test_bridge_buffer_is_limited(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        time.sleep(1.0)
        batch = s.take_imu()
        assert len(batch["timestamp"]) <= 200 and batch["dropped"] > 100, (len(batch["timestamp"]), batch["dropped"])
        assert s.take_imu()["dropped"] == 0
        s.stop()
        assert s.start("slam", 5.0, 1) and s.take_imu()["dropped"] == 0      # a new session starts empty
        s.stop(); print("OK")
    """, ODINLIB_IMU_BUFFER="200").wait()
    assert run.code == 0 and "OK" in run.out, run.err


def test_record_imu_command(program, tmp_path):
    path = tmp_path / "imu.csv"
    run = program(f"""
        import odinlib.cli
        sys.exit(odinlib.cli.main(["record-imu", "-o", {str(path)!r}, "-d", "1.5"]))
    """).wait()
    assert run.code == 0 and "Saved" in run.out, run.out + run.err
    rows = list(csv.reader(open(path)))
    assert rows[0] == list(COLUMNS) and 400 < len(rows) - 1 < 900          # 1.5 s at 400 Hz
    stamps = np.array([int(row[0]) for row in rows[1:]])
    assert np.all(np.diff(stamps) == PERIOD)


def test_record_imu_command_stops_on_ctrl_c(program, tmp_path):
    path = tmp_path / "imu.csv"
    run = program(f"""
        import odinlib.cli
        print("READY", flush=True)
        sys.exit(odinlib.cli.main(["record-imu", "-o", {str(path)!r}]))
    """).wait_for("READY").signal(signal.SIGINT, after=2.0).wait()
    assert run.code == 0 and "Saved" in run.out and len(open(path).readlines()) > 200, run.out + run.err
