import importlib
import subprocess
import sys
from importlib import metadata

import pytest

import odinlib
from odinlib._versions import installed_releases, releases

EXPECTED = {
    "start", "stop", "connected", "counts", "get_rgb", "get_cloud", "get_odom", "get_odom_hf",
    "get_depth", "get_dtof_cloud", "get_imu", "get_calibration", "get_calib_file", "get_version",
    "set_custom_parameter", "save_map", "problem",
}


def test_versions_agree():
    assert odinlib.__version__ == metadata.version("odinlib")


def test_every_release_is_built_by_default():
    assert [sdk.id for sdk in installed_releases()] == [sdk.id for sdk in releases()]


@pytest.mark.parametrize("sdk", releases(), ids=lambda sdk: sdk.id)
def test_bridge_module_has_the_whole_api(sdk):
    if not sdk.installed:
        pytest.skip(f"SDK {sdk.id} is not built into this installation")
    module = importlib.import_module(f"odinlib.{sdk.module}")
    assert module.SDK_ID == sdk.id
    assert EXPECTED <= {name for name in dir(module.OdinSensor) if not name.startswith("_")}
    assert callable(module.probe_firmware)


def test_all_releases_load_together():
    """Every SDK module must be able to live in one process (module-local types)."""
    code = "\n".join(
        ["import importlib", "loaded = []"]
        + [f"loaded.append(importlib.import_module('odinlib.{sdk.module}'))" for sdk in installed_releases()]
        + ["print(len(loaded))"]
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str(len(installed_releases()))


def test_wrapper_exposes_every_native_method():
    for name in EXPECTED:
        assert hasattr(odinlib.OdinSensor, name), name


def test_sensor_stops_itself_at_exit(monkeypatch):
    """A sensor left running is stopped when the program ends."""
    from odinlib import _sensor

    stopped = []

    class Stub:
        def stop(self):
            stopped.append(self)

    stub = Stub()
    monkeypatch.setattr(_sensor, "_running", [stub])
    _sensor._stop_running_sensors()
    assert stopped == [stub]
