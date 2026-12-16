"""Checks against a real Odin, skipped unless asked for:

    ODINLIB_HARDWARE=1 pytest tests/test_hardware.py -s       # detection and SLAM mode
    ODINLIB_HARDWARE=raw pytest tests/test_hardware.py -s     # raw mode

They are apart because the Odin cannot run SLAM after raw mode until it is
power-cycled (firmware 0.12.0). Each session runs in a program of its own, and a
program is never killed: that could leave the Odin streaming. One that overruns
is interrupted like Ctrl-C would, and if it does not end even then, it is left
running and its process id is reported.
"""

import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

import odinlib

WANTED = os.environ.get("ODINLIB_HARDWARE", "")
STATE_HOME = os.environ.get("XDG_STATE_HOME")                # before conftest.py replaces it

slam_mode = pytest.mark.skipif(WANTED != "1", reason="needs an Odin: ODINLIB_HARDWARE=1")
raw_mode = pytest.mark.skipif(WANTED != "raw", reason="needs an Odin: ODINLIB_HARDWARE=raw")


def run_program(code: str, timeout: float = 150.0, stop_with: "signal.Signals | None" = None):
    """Run a program; with `stop_with`, send it that signal 3 s after it printed STREAMING.
    Returns (exit code, output)."""
    env = {key: value for key, value in os.environ.items() if key != "XDG_STATE_HOME"}
    if STATE_HOME:
        env["XDG_STATE_HOME"] = STATE_HOME                   # the real one, so that raw mode is remembered
    code = "import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n" + textwrap.dedent(code)
    process = subprocess.Popen([sys.executable, "-u", "-c", code], env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    output: list[str] = []
    streaming = threading.Event()

    def read() -> None:
        for line in process.stdout:
            output.append(line)
            if line.strip().endswith("STREAMING"):
                streaming.set()

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    if stop_with is not None and streaming.wait(40):
        time.sleep(3)
        process.send_signal(stop_with)
    try:
        process.wait(timeout)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(120)
        except subprocess.TimeoutExpired:
            pass
        raise AssertionError(f"process {process.pid} did not end in time (now: {process.poll()}):\n"
                             + "".join(output)[-2000:])
    reader.join(5)
    text = re.sub(r"\x1b\[[0-9;]*m", "", "".join(output))              # the SDK logs in colour
    own = [line for line in text.splitlines() if line and not re.match(r"\[\d{4}:", line)]      # not the SDK's
    print("\n" + "\n".join(own)[-1500:])
    return process.returncode, text


@slam_mode
def test_detect_reads_the_firmware():
    found = odinlib.detect()
    print("\nfirmware", found.firmware, "-> SDK", found.sdk.id)
    assert found.versions["soc"]


@slam_mode
def test_slam_streaming_gives_pose_cloud_and_rgb():
    code, output = run_program("""
        import time, odinlib
        with odinlib.OdinSensor() as odin:
            time.sleep(6)
            counts = odin.counts()
            cloud, rgb, pose = odin.get_cloud(), odin.get_rgb(), odin.get_odom()
            xyz, colours = odinlib.cloud_to_points(cloud)
            assert counts["odom"] > 30 and counts["imu"] > 1000 and counts["rgb"] > 30, counts
            assert cloud["n"] > 0 and len(xyz) == cloud["n"] and len(colours) == cloud["n"]
            assert rgb["width"] > 0 and pose is not None
            matrix = odinlib.pose_to_matrix(pose)
            assert abs(abs(matrix[3, 3]) - 1) < 1e-9
            assert odin.get_version()["soc"] and odin.problem == ""
            begin = time.time()
        print("SLAM OK", counts, "stopped in %.1f s" % (time.time() - begin))
    """)
    assert code == 0 and "SLAM OK" in output


STREAM_FOR_EVER = """
    import time, odinlib
    with odinlib.OdinSensor() as odin:
        print("STREAMING", flush=True)
        while True:
            time.sleep(0.5)
"""


@slam_mode
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupted_program_leaves_the_odin_usable(signum):
    code, output = run_program(STREAM_FOR_EVER, stop_with=signum)
    assert "STREAMING" in output and code != 0
    assert odinlib.detect().versions["soc"]


@slam_mode
def test_forgotten_stop_leaves_the_odin_usable():
    code, output = run_program("""
        import time, odinlib
        odin = odinlib.OdinSensor()
        assert odin.start(), odin.problem
        time.sleep(3)
    """)
    assert code == 0
    assert odinlib.detect().versions["soc"]


@slam_mode
def test_stop_right_after_start():
    code, output = run_program("""
        import time, odinlib
        odin = odinlib.OdinSensor()
        assert odin.start(), odin.problem
        begin = time.time()
        odin.stop()
        print("STOPPED in %.1f s" % (time.time() - begin))
    """)
    assert code == 0 and "STOPPED" in output
    assert odinlib.detect().versions["soc"]


@slam_mode
def test_two_sessions_in_one_program():
    code, output = run_program("""
        import time, odinlib
        odin = odinlib.OdinSensor()
        for number in (1, 2):
            assert odin.start(), odin.problem
            time.sleep(6)
            counts = odin.counts()
            print("SESSION", number, counts)
            assert counts["odom"] > 30 and counts["cloud"] > 30 and counts["odom_hf"] > 1000, counts
            begin = time.time()
            odin.stop()
            print("stopped in %.1f s" % (time.time() - begin))
        print("BOTH OK")
    """)
    assert code == 0 and "BOTH OK" in output
    assert odinlib.detect().versions["soc"]


@slam_mode
def test_imu_recording_has_every_sample(tmp_path):
    path = tmp_path / "imu.csv"
    code, output = run_program(f"""
        import time, odinlib
        with odinlib.OdinSensor() as odin, odinlib.ImuRecorder(odin, {str(path)!r}) as imu:
            time.sleep(10)
        print("IMU", imu.written, "samples", round(imu.rate, 1), "per second", imu.missing, "missing")
    """)
    assert code == 0 and "IMU" in output
    stamps = [int(line.split(",")[0]) for line in path.read_text().splitlines()[1:]]
    steps = [(b - a) / 1e6 for a, b in zip(stamps, stamps[1:])]
    assert len(stamps) > 3500 and max(steps) < 1.5 * sorted(steps)[len(steps) // 2]       # no gap
    assert " 0 missing" in output


@raw_mode
def test_raw_depth_is_in_metres_and_matches_the_cloud():
    code, output = run_program("""
        import time, numpy as np, odinlib
        odin = odinlib.OdinSensor()
        assert odin.start(mode="raw", wait_s=20), odin.problem
        try:
            deadline = time.time() + 10
            while time.time() < deadline and (odin.get_depth() is None or odin.get_dtof_cloud() is None):
                time.sleep(0.1)
            depth, cloud = odin.get_depth(), odin.get_dtof_cloud()
            assert depth is not None and cloud is not None
            z = cloud["xyz"][..., 2]
            valid = (depth["depth"] > 0) & (z > 0)
            assert valid.sum() > 500, int(valid.sum())
            assert float(np.abs(depth["depth"][valid] - z[valid]).max()) < 0.02
            assert 0.01 < float(np.median(depth["depth"][valid])) < 30
            print("RAW OK median depth", float(np.median(depth["depth"][valid])), "m")
        finally:
            odin.stop()
    """)
    assert code == 0 and "RAW OK" in output
