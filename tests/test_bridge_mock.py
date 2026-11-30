"""The C++ bridge against a mock SDK (tests/mock/mock_sdk.cpp): no device needed.

Mostly about how a session ends. An Odin that is left streaming refuses new
connections until it is power-cycled, so every way a program can end must stop
it. The bridge is compiled with the mock once per test run; this is skipped when
there is no C++ compiler, no pybind11, or no SDK headers in the build cache.
"""

import os
import shutil
import signal
import subprocess
import sys
import sysconfig
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STOP = ["stop_stream", "stopped", "close", "destroy"]


def _sdk_headers() -> Path:
    cache = os.environ.get("ODINLIB_SDK_CACHE")
    if not cache:
        cache = os.path.join(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache", "odinlib", "sdk")
    return Path(cache) / "0.12.0" / "include"


@pytest.fixture(scope="session")
def mock_module(tmp_path_factory):
    compiler = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("no C++ compiler")
    pybind11 = pytest.importorskip("pybind11")
    headers = _sdk_headers()
    if not (headers / "lidar_api.h").is_file():
        pytest.skip(f"the SDK headers are not in {headers}: build odinlib once")
    build = tmp_path_factory.mktemp("mock")
    source = (ROOT / "cpp" / "module.cpp.in").read_text()
    source = source.replace("@ODINLIB_MODULE@", "_sdk_0_12_0").replace("@ODINLIB_SDK_ID@", "mock")
    (build / "module.cpp").write_text(source)
    target = build / "_sdk_0_12_0.so"
    done = subprocess.run(
        [compiler, "-std=c++17", "-O1", "-Wall", "-fPIC", "-shared", "-fvisibility=hidden", "-pthread",
         "-I", str(headers), "-I", str(ROOT / "cpp"), "-I", pybind11.get_include(),
         "-I", sysconfig.get_paths()["include"],
         str(build / "module.cpp"), str(ROOT / "tests" / "mock" / "mock_sdk.cpp"),
         "-Wl,--wrap=__cxa_atexit", "-o", str(target)],
        capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    return target


# What every program below starts with: `sdk` is the bridge with the mock, and
# odinlib.OdinSensor(sdk="0.12.0") uses it too. The signals are reset because they are
# ignored in programs started by nohup or in the background.
PRELUDE = """
import importlib.machinery, importlib.util, os, signal, sys, threading, time
signal.signal(signal.SIGINT, signal.default_int_handler)
for signum in (signal.SIGTERM, signal.SIGHUP): signal.signal(signum, signal.SIG_DFL)
loader = importlib.machinery.ExtensionFileLoader("odinlib._sdk_0_12_0", os.environ["MOCK_SO"])
sdk = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
loader.exec_module(sdk)
sys.modules["odinlib._sdk_0_12_0"] = sdk
import odinlib, odinlib._sensor
odinlib._sensor.resolve_release = lambda *a: (odinlib.releases()[1], "mock")
from odinlib import _last_mode
_last_mode.usb_address = lambda: os.environ.get("MOCK_USB", "boot:2:7")
"""


class Program:
    """A Python program that uses the mock Odin."""

    def __init__(self, mock_module, tmp_path, code, **env):
        self.log = tmp_path / "calls.log"
        self.begin = time.time()
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-c", PRELUDE + textwrap.dedent(code)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "MOCK_SO": str(mock_module), "MOCK_LOG": str(self.log),
                 "ODINLIB_SETTLE_S": "0", "ODINLIB_STOP_LIMIT_S": "20", **env})

    def wait_for(self, line):
        while True:
            text = self.process.stdout.readline()
            assert text, "the program ended early:\n" + self.process.stderr.read()
            if text.strip() == line:
                return self

    def signal(self, signum, after=0.3):
        time.sleep(after)
        self.process.send_signal(signum)
        return self

    def wait(self):
        try:
            self.out, self.err = self.process.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            self.process.kill()
            raise
        self.seconds = time.time() - self.begin
        self.code = self.process.returncode
        return self

    @property
    def calls(self):
        return self.log.read_text().split() if self.log.exists() else []


@pytest.fixture
def program(mock_module, tmp_path):
    started = []

    def start(code, **env):
        started.append(Program(mock_module, tmp_path, code, **env))
        return started[-1]

    yield start
    for item in started:
        if item.process.poll() is None:
            item.process.kill()


# --------------------------------------------------------------- normal use

def test_streams_data_and_stops(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 5.0, 1) and s.connected() and s.problem() == ("", 0)
        time.sleep(0.5)
        odom, cloud = s.get_odom(), s.get_cloud()
        assert abs(odom["pos"][0] - 1.5) < 1e-9 and odom["quat_xyzw"][3] == 1.0
        assert cloud["n"] == 2 and cloud["xyzrgba"][0, 0] == 10000
        assert s.get_version()["soc"] == (0, 12, 0)
        s.stop()
        assert not s.connected() and s.get_version() is None and s.set_custom_parameter("x", 1) == -1
        print("OK")
    """).wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls == ["system_init", "create", "open", "start_stream", *STOP]      # and no deinit


def test_with_block(program):
    run = program("""
        with odinlib.OdinSensor(sdk="0.12.0") as odin:
            time.sleep(0.2)
            assert odin.get_odom() and odin.problem == ""
        print("OK")
    """).wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls[-4:] == STOP


def test_unknown_mode(program):
    run = program("""
        for sensor in (sdk.OdinSensor(), odinlib.OdinSensor(sdk="0.12.0")):
            try: sensor.start("SLAM", 1.0, 1)
            except ValueError as exc: print("ERROR", exc)
    """).wait()
    assert run.code == 0 and run.out.count('must be "slam" or "raw"') == 2, run.err
    assert run.calls == []


def test_options_are_applied_before_streaming(program, tmp_path):
    saved = tmp_path / "map.bin"
    saved.write_text("")
    run = program(f"""
        odin = odinlib.OdinSensor(sdk="0.12.0")
        assert odin.start(depth_odr=1, relocalization_map={str(saved)!r}), odin.problem
        odin.stop()
        assert odin.start(depth_odr=0), odin.problem
        odin.stop()
    """).wait()
    assert run.code == 0, run.err
    assert run.calls == ["system_init", "create", "open", "depth_odr=1", f"map={saved}", "start_stream", *STOP,
                         "create", "open", "depth_odr=0", "start_stream", *STOP]


def test_calibration_file(program, tmp_path):
    run = program(f"""
        with odinlib.OdinSensor(sdk="0.12.0") as odin:
            print("FILE", odin.get_calib_file({str(tmp_path)!r}))
            for call in (odin.get_calib_file, odin.save_map):
                try: call({str(tmp_path / "missing")!r})
                except NotADirectoryError as exc: print("MISSING", exc)
    """).wait()
    assert run.code == 0 and f"FILE {tmp_path}/calib.yaml" in run.out and run.out.count("MISSING") == 2, run.err
    assert (tmp_path / "calib.yaml").exists()


def test_stop_waits_for_a_device_call(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        saver = threading.Thread(target=s.save_map, args=("/tmp", "map"))
        saver.start(); time.sleep(0.2)
        s.stop(); saver.join()
    """).wait()
    assert run.code == 0, run.err
    assert run.calls[-6:] == ["save_map", "map_saved", *STOP]


# -------------------------------------------------------- raw, then SLAM

RAW = """
    odin = odinlib.OdinSensor(sdk="0.12.0")
    assert odin.start(mode="raw"); odin.stop(); print("RAW")
"""
SLAM = """
    try:
        with odinlib.OdinSensor(sdk="0.12.0"): print("SLAM")
    except odinlib.OdinSessionError as exc: print("REFUSED", exc)
"""


def test_slam_after_raw_is_refused(program):
    assert "RAW" in program(RAW).wait().out
    assert "RAW" in program(RAW).wait().out                              # raw again is fine
    run = program(SLAM).wait()
    assert run.code == 0 and "REFUSED The Odin was last used in raw mode" in run.out, run.err
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0")
        assert odin.start(after_raw=True); odin.stop(); print("SLAM")
    """).wait()
    assert run.code == 0 and "SLAM" in run.out, run.err
    assert "SLAM" in program(SLAM).wait().out                            # the last mode is SLAM now


def test_slam_after_raw_and_a_power_cycle(program):
    assert "RAW" in program(RAW).wait().out
    assert "SLAM" in program(SLAM, MOCK_USB="boot:2:8").wait().out


def test_raw_after_slam_is_fine(program):
    assert "SLAM" in program(SLAM).wait().out
    assert "RAW" in program(RAW).wait().out


def test_a_raw_session_that_connected_late_is_remembered(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0")
        assert odin.start(mode="raw", wait_s=0.2) is False
        while not odin.connected(): time.sleep(0.05)
        odin.stop()
    """, MOCK_OPEN_SLEEP_S="0.5").wait()
    assert run.code == 0, run.err
    assert "REFUSED" in program(SLAM).wait().out


# ------------------------------------------------------------ not connected

def test_no_device(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 0.5, 1) is False and s.problem() == ("", 0)
        s.stop()
        assert s.start("slam", 0.5, 1) is False      # allowed: nothing has connected yet
        s.stop()
        try:
            with odinlib.OdinSensor(sdk="0.12.0"): pass
        except odinlib.OdinConnectionError as exc: print(exc)
    """, MOCK_NO_ATTACH="1").wait()
    assert run.code == 0 and "did not connect in time" in run.out, run.err
    assert run.calls == ["system_init"]


def test_a_streaming_device_is_left_alone(program):
    run = program("""
        try:
            odin = odinlib.OdinSensor(sdk="0.12.0")
            odin.start(wait_s=0.6); print(odin.problem)
            odin.stop()
            with odinlib.OdinSensor(sdk="0.12.0"): pass
        except odinlib.OdinConnectionError as exc: print(exc)
    """, MOCK_STATE="3").wait()
    assert run.code == 0 and run.out.count("power-cycle the Odin") == 2, run.err
    assert run.calls == ["system_init"]


@pytest.mark.parametrize("env, step, cleanup", [
    ({"MOCK_OPEN_RC": "-7"}, "open", ["destroy"]),
    ({"MOCK_DEPTH_RC": "-7"}, "depth_odr", ["close", "destroy"]),
    ({"MOCK_MAP_RC": "-7"}, "relocalization_map", ["close", "destroy"]),
    ({"MOCK_START_RC": "-7"}, "start", ["close", "destroy"]),
])
def test_failed_connection_is_explained(program, env, step, cleanup):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0")
        assert odin.start(wait_s=0.6, depth_odr=2, relocalization_map=os.environ["MOCK_SO"]) is False
        print(odin.problem)
        odin.stop()
    """, **env).wait()
    assert run.code == 0 and f"step '{step}'" in run.out and "code -7" in run.out, run.err
    assert run.calls[-len(cleanup):] == cleanup


def test_retry_after_a_failed_connection_uses_the_attached_device(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 0.6, 1) is False
        s.stop()
        os.environ["MOCK_OPEN_RC"] = "0"
        assert s.start("slam", 5.0, 1)
        s.stop()
    """, MOCK_OPEN_RC="-7").wait()
    assert run.code == 0, run.err
    assert run.calls == ["system_init", "create", "open", "destroy", "create", "open", "start_stream", *STOP]


def test_start_again_keeps_waiting(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 0.3, 1) is False      # still opening
        assert s.start("slam", 5.0, 1) is True
        s.stop()
    """, MOCK_OPEN_SLEEP_S="1").wait()
    assert run.code == 0, run.err
    assert run.calls[-4:] == STOP


def test_connecting_too_late_does_not_start_the_stream(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 0.4, 1) is False      # still opening
        s.stop()                                     # waits for it
        print("OK")
    """, MOCK_OPEN_SLEEP_S="1.5").wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls == ["system_init", "create", "open", "close", "destroy"]


def test_a_stream_that_starts_while_stopping_is_stopped_again(program):
    run = program("""
        s = sdk.OdinSensor()
        assert s.start("slam", 0.4, 1) is False      # the stream is being started
        s.stop()
        assert not s.connected() and s.get_version() is None
        print("OK")
    """, MOCK_START_SLEEP_S="1.5").wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls == ["system_init", "create", "open", "start_stream", *STOP]


def test_unplugged_device(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
        time.sleep(1.0)
        assert not odin.connected(); print(odin.problem)
        odin.stop()
    """, MOCK_DETACH_AFTER_S="0.4").wait()
    assert run.code == 0 and "was disconnected" in run.out, run.err
    assert "stop_stream" not in run.calls


# -------------------------------------------------------- one at a time

def test_several_sessions(program):
    run = program("""
        s = sdk.OdinSensor()
        for _ in range(3):
            assert s.start("slam", 5.0, 1), s.problem()
            assert s.counts()["odom"] < 20, s.counts()         # counted from zero again
            time.sleep(0.5)
            assert s.get_odom() and s.counts()["odom"] > 20, s.counts()
            s.stop()
        for _ in range(2):
            with odinlib.OdinSensor(sdk="0.12.0") as odin:
                time.sleep(0.2); assert odin.get_odom()
        print("OK")
    """).wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls == ["system_init"] + 5 * ["create", "open", "start_stream", *STOP]


def test_start_waits_for_a_stop_in_another_thread(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        stopper = threading.Thread(target=s.stop); stopper.start(); time.sleep(0.2)
        other = sdk.OdinSensor(); assert other.start("slam", 5.0, 1), other.problem()
        stopper.join(); other.stop(); print("OK")
    """, MOCK_STOP_SLEEP_S="1").wait()
    assert run.code == 0 and "OK" in run.out, run.err
    assert run.calls == ["system_init"] + 2 * ["create", "open", "start_stream", *STOP]


def test_old_frames_are_not_returned_in_a_new_session(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        time.sleep(0.3); s.stop(); assert s.get_odom()
        os.environ["MOCK_OPEN_RC"] = "-7"
        assert s.start("slam", 0.3, 1) is False
        assert s.get_odom() is None and s.get_cloud() is None and s.counts()["odom"] == 0
        s.stop(); print("OK")
    """).wait()
    assert run.code == 0 and "OK" in run.out, run.err


def test_no_session_after_one_that_did_not_stop(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1); s.stop()
        for sensor in (s, sdk.OdinSensor()):
            try: sensor.start("slam", 1.0, 1)
            except RuntimeError as exc: print("REFUSED", exc)
        try: odinlib.OdinSensor(sdk="0.12.0").start()
        except odinlib.OdinSessionError as exc: print("REFUSED", exc)
    """, MOCK_STOP_SLEEP_S="300", ODINLIB_STOP_LIMIT_S="0.5").wait()
    assert run.code == 0 and run.out.count("REFUSED the previous session") == 3, run.err
    assert run.seconds < 30


def test_two_sensors_at_once_are_refused(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        try: sdk.OdinSensor().start("slam", 1.0, 1)
        except RuntimeError as exc: print("REFUSED", exc)
        assert s.connected(); s.stop()
    """).wait()
    assert run.code == 0 and "REFUSED another OdinSensor is already running" in run.out, run.err
    assert run.calls.count("create") == 1 and run.calls[-4:] == STOP


# ----------------------------------------------------- every way to end

def test_a_slow_device_is_waited_for(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1); s.stop()
    """, MOCK_STOP_SLEEP_S="2").wait()
    assert run.code == 0 and "WARNING" not in run.err and run.seconds > 2
    assert run.calls[-4:] == STOP


def test_the_device_settles_before_it_is_stopped(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        begin = time.time(); s.stop(); print("WAITED", time.time() - begin > 1.5)
    """, ODINLIB_SETTLE_S="2").wait()
    assert run.code == 0 and "WAITED True" in run.out, run.err


def test_a_dead_device_does_not_hang_the_program(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1); s.stop()
    """, MOCK_STOP_SLEEP_S="300", ODINLIB_STOP_LIMIT_S="1").wait()
    assert run.code == 0 and "did not stop in time" in run.err and run.seconds < 20


def test_forgotten_stop(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
    """, MOCK_STOP_SLEEP_S="0.5").wait()
    assert run.code == 0, run.err
    assert run.calls[-4:] == STOP


def test_dropped_sensor(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        del s
        print("DROPPED"); time.sleep(0.3)             # late callbacks must not touch freed memory
    """, MOCK_STOP_SLEEP_S="0.5").wait()
    assert run.code == 0 and "DROPPED" in run.out, run.err
    assert run.calls[-4:] == STOP


def test_exception_in_the_program(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
        raise RuntimeError("bug")
    """).wait()
    assert run.code == 1 and "bug" in run.err
    assert run.calls[-4:] == STOP


def test_ctrl_c_while_streaming(program):
    run = program("""
        with odinlib.OdinSensor(sdk="0.12.0"):
            print("READY")
            while True: time.sleep(0.1)
    """).wait_for("READY").signal(signal.SIGINT).wait()
    assert run.code != 0 and "KeyboardInterrupt" in run.err
    assert run.calls[-4:] == STOP


def test_ctrl_c_while_connecting(program):
    run = program("""
        print("READY")
        with odinlib.OdinSensor(sdk="0.12.0"): pass
    """, MOCK_OPEN_SLEEP_S="2").wait_for("READY").signal(signal.SIGINT, after=0.8).wait()
    assert run.code != 0 and "KeyboardInterrupt" in run.err
    assert run.calls == ["system_init", "create", "open", "close", "destroy"]


def test_ctrl_c_while_stopping_lets_the_stop_finish(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        print("READY")
        try: s.stop()
        except KeyboardInterrupt: print("RAISED")
    """, MOCK_STOP_SLEEP_S="2").wait_for("READY").signal(signal.SIGINT).wait()
    assert run.code == 0 and "RAISED" in run.out and "Press Ctrl-C again" in run.err
    assert run.calls[-4:] == STOP


def test_second_ctrl_c_while_stopping_gives_up(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        print("READY")
        try: s.stop()
        except KeyboardInterrupt: print("RAISED"); os._exit(3)
    """, MOCK_STOP_SLEEP_S="300", ODINLIB_STOP_LIMIT_S="300")
    run.wait_for("READY").signal(signal.SIGINT).signal(signal.SIGINT, after=1.0).wait()
    assert run.code == 3 and "RAISED" in run.out and "interrupted while stopping" in run.err
    assert run.seconds < 20


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_terminated_while_streaming(program, signum):
    run = program("""
        with odinlib.OdinSensor(sdk="0.12.0"):
            print("READY")
            while True: time.sleep(0.1)
    """).wait_for("READY").signal(signum).wait()
    assert run.code == -signum                         # ends like it would without odinlib
    assert run.calls[-4:] == STOP


def test_terminated_while_stopping(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
        print("READY")
        odin.stop(); print("NOT REACHED")
    """, MOCK_STOP_SLEEP_S="1.5").wait_for("READY").signal(signal.SIGTERM).wait()
    assert run.code == -signal.SIGTERM and "NOT REACHED" not in run.out
    assert run.calls[-4:] == STOP


def test_the_programs_own_signal_handler_is_left_alone(program):
    run = program("""
        def mine(signum, frame): print("MINE"); sys.exit(5)
        signal.signal(signal.SIGTERM, mine)
        with odinlib.OdinSensor(sdk="0.12.0"):
            print("READY")
            while True: time.sleep(0.1)
    """).wait_for("READY").signal(signal.SIGTERM).wait()
    assert run.code == 5 and "MINE" in run.out
    assert run.calls[-4:] == STOP


def test_signal_handlers_are_removed_after_the_session(program):
    run = program("""
        with odinlib.OdinSensor(sdk="0.12.0"):
            assert signal.getsignal(signal.SIGTERM) is odinlib._sensor._on_termination
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    """).wait()
    assert run.code == 0, run.err


def test_start_from_another_thread(program):
    run = program("""
        def work():
            with odinlib.OdinSensor(sdk="0.12.0"): time.sleep(0.2)
        thread = threading.Thread(target=work); thread.start(); thread.join()
    """).wait()
    assert run.code == 0 and run.err == ""
    assert run.calls[-4:] == STOP


# ------------------------------------------------------- forked children

def test_a_forked_child_does_not_stop_the_parents_odin(program):
    run = program("""
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
        child = os.fork()
        if child == 0:
            try: odinlib.OdinSensor(sdk="0.12.0").start()
            except odinlib.OdinSessionError as exc: print("CHILD", exc)
            odin.stop()
            sys.exit(0)                                # runs the exit handlers too
        assert os.waitpid(child, 0)[1] == 0
        print("CALLS", open(os.environ["MOCK_LOG"]).read().split())
        assert odin.connected(); odin.stop()
    """).wait()
    assert run.code == 0 and "CHILD a forked process cannot use" in run.out, run.out + run.err
    assert "CALLS ['system_init', 'create', 'open', 'start_stream']" in run.out
    assert run.calls[-4:] == STOP and run.calls.count("stop_stream") == 1


def test_a_terminated_child_ends_as_usual(program):
    run = program("""
        import multiprocessing
        odin = odinlib.OdinSensor(sdk="0.12.0"); assert odin.start()
        child = multiprocessing.get_context("fork").Process(target=time.sleep, args=(60,))
        child.start(); time.sleep(0.3); child.terminate(); child.join()
        print("EXIT", child.exitcode); assert odin.connected(); odin.stop()
    """).wait()
    assert run.code == 0 and "EXIT -15" in run.out, run.err
    assert run.calls.count("stop_stream") == 1


# ------------------------------------------------------------------- probe

def test_probe_reads_the_firmware(program):
    run = program("""
        result = sdk.probe_firmware(5.0)
        assert result["ok"] and result["versions"]["soc"] == (0, 12, 0), result
        print("OK", result["serial"], flush=True); os._exit(0)
    """).wait()
    assert run.code == 0 and "OK MOCK-01" in run.out, run.err
    assert "start_stream" not in run.calls and "open" not in run.calls


@pytest.mark.parametrize("env, stage", [({"MOCK_NO_ATTACH": "1"}, "attach"), ({"MOCK_STATE": "3"}, "busy")])
def test_probe_failures(program, env, stage):
    run = program("""
        print(sdk.probe_firmware(1.0)["stage"], flush=True); os._exit(0)
    """, **env).wait()
    assert run.out.strip() == stage and run.calls == ["system_init"], run.err


def test_probe_is_refused_during_a_session(program):
    run = program("""
        s = sdk.OdinSensor(); assert s.start("slam", 5.0, 1)
        print(sdk.probe_firmware(1.0)["stage"]); s.stop()
    """).wait()
    assert run.out.strip() == "process" and run.calls.count("system_init") == 1, run.err
