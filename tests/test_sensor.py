from types import SimpleNamespace

import pytest

import odinlib._sensor as sensor_module
from odinlib._detect import DetectionError
from odinlib._sensor import OdinSensor, resolve_release
from odinlib._versions import FirmwareUnknown, SdkNotInstalled, release_by_id, releases, save_firmware


@pytest.fixture
def fake_native(monkeypatch):
    """Native OdinSensor for the chosen SDK, without loading any real module."""
    created = []

    class Native:
        def __init__(self):
            created.append(self)
            self.calls = []

        def start(self, *args):
            self.calls.append(("start", *args))
            return True

        def stop(self):
            self.calls.append(("stop",))

        def connected(self):
            return True

        def get_odom(self):
            return {"pos": [1, 2, 3]}

    loaded = []

    def load(name):
        loaded.append(name)
        return type("Module", (), {"OdinSensor": Native})

    def choose(firmware, installed=None):
        return release_by_id("0.12.0" if firmware.startswith("0.12") else "0.14.5")

    monkeypatch.setattr(sensor_module, "importlib", SimpleNamespace(import_module=load))
    monkeypatch.setattr(sensor_module, "select_sdk", choose)
    return created, loaded


def test_firmware_argument_wins(fake_native):
    created, loaded = fake_native
    odin = OdinSensor(firmware="0.12.0")
    assert odin.sdk == "0.12.0"
    assert loaded == ["odinlib._sdk_0_12_0"]
    assert "firmware 0.12.0 (argument)" in repr(odin)


def test_environment_and_saved_setting(fake_native, monkeypatch):
    save_firmware("0.12.0")
    assert resolve_release()[0].id == "0.12.0"
    monkeypatch.setenv("ODINLIB_FIRMWARE", "0.14.2")
    release, source = resolve_release()
    assert release.id == "0.14.5" and "ODINLIB_FIRMWARE" in source


def test_detects_when_nothing_is_set(fake_native, monkeypatch):
    class Found:
        sdk = release_by_id("0.12.0")
        firmware = "0.12.0"

    seen = {}
    monkeypatch.setattr(sensor_module, "detect", lambda save: seen.setdefault("save", save) and Found())
    release, source = resolve_release()
    assert release.id == "0.12.0" and "detected" in source and seen["save"] is True


def test_failed_detection_explains_what_to_do(fake_native, monkeypatch):
    def no_device(save):
        raise DetectionError("No Odin found within 8 s.", "attach")

    monkeypatch.setattr(sensor_module, "detect", no_device)
    with pytest.raises(FirmwareUnknown, match="odinlib detect"):
        OdinSensor()


def test_sdk_argument_must_be_installed(monkeypatch):
    missing = release_by_id("0.12.0")
    monkeypatch.setattr(type(missing), "installed", property(lambda self: False))
    with pytest.raises(SdkNotInstalled, match="0.12.0"):
        OdinSensor(sdk="0.12.0")


def test_unknown_sdk_lists_known_ones():
    with pytest.raises(ValueError, match="0.14.5"):
        OdinSensor(sdk="9.9.9")


def test_context_manager_starts_and_stops(fake_native):
    created, _ = fake_native
    with OdinSensor(firmware="0.12.0") as odin:
        assert odin.connected()
        assert odin.get_odom() == {"pos": [1, 2, 3]}
    assert created[0].calls == [("start", "slam", 10.0, 1, -1, ""), ("stop",)]


def test_start_options(fake_native, tmp_path):
    created, _ = fake_native
    odin = OdinSensor(firmware="0.12.0")
    saved = tmp_path / "map.bin"
    with pytest.raises(FileNotFoundError, match="map.bin"):
        odin.start(relocalization_map=saved)
    saved.write_text("")
    odin.start(mode="slam", wait_s=3, depth_odr=0, relocalization_map=saved)
    odin.stop()
    assert created[0].calls == [("start", "slam", 3, 2, 0, str(saved)), ("stop",)]


def test_context_manager_raises_when_not_connected(fake_native, monkeypatch):
    created, _ = fake_native
    odin = OdinSensor(firmware="0.12.0")
    odin._native.start = lambda *a: False
    odin._native.connected = lambda: False
    from odinlib import OdinConnectionError
    for problem, text in ((("", 0), "did not connect in time"), (("streaming", 0), "power-cycle"),
                          (("detached", 0), "was disconnected"), (("open", -3), r"step 'open'.*code -3")):
        odin._native.problem = lambda: problem
        with pytest.raises(OdinConnectionError, match=text):
            odin.__enter__()
        assert created[0].calls[-1] == ("stop",)


def test_releases_have_distinct_modules():
    assert len({sdk.module for sdk in releases()}) == len(releases())


def test_second_session_is_explained(fake_native):
    created, _ = fake_native
    odin = OdinSensor(firmware="0.12.0")

    def refuse(*args):
        raise RuntimeError("this program already had an Odin session")

    odin._native.start = refuse
    from odinlib import OdinSessionError
    with pytest.raises(OdinSessionError, match="already had"):
        odin.start()
    from odinlib import _sensor
    assert odin not in _sensor._running
