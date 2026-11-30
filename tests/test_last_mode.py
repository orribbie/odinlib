import pytest

from odinlib import _last_mode
from odinlib._last_mode import last_mode, remember, usb_address


@pytest.fixture
def usb(tmp_path, monkeypatch):
    """A made-up /sys/bus/usb/devices; returns a function that plugs a device in."""
    devices = tmp_path / "devices"
    devices.mkdir()
    (tmp_path / "boot_id").write_text("boot-1\n")

    def plug(name, vendor="2207", product="0019", bus=2, number=7):
        directory = devices / name
        directory.mkdir(exist_ok=True)
        for key, value in (("idVendor", vendor), ("idProduct", product), ("busnum", bus), ("devnum", number)):
            (directory / key).write_text(f"{value}\n")

    monkeypatch.setattr(_last_mode, "usb_address", lambda: usb_address(devices, tmp_path / "boot_id"))
    return plug


def test_address_of_the_odin(tmp_path, usb):
    assert _last_mode.usb_address() is None
    usb("1-1", vendor="1d6b", product="0002")
    assert _last_mode.usb_address() is None
    usb("2-3.2")
    assert _last_mode.usb_address() == "boot-1:2:7"
    assert usb_address(tmp_path / "missing", tmp_path / "boot_id") is None


def test_mode_is_remembered_until_the_odin_is_plugged_in_again(usb):
    usb("2-3.2", number=7)
    assert last_mode() is None
    remember("raw")
    assert last_mode() == "raw"
    usb("2-3.2", number=8)                 # power-cycled
    assert last_mode() is None
    remember("slam")
    assert last_mode() == "slam"


def test_nothing_is_remembered_without_a_device(usb):
    remember("raw")
    assert last_mode() is None


def test_damaged_state_file(usb):
    usb("2-3.2")
    remember("raw")
    for content in ("", "{", "[]", "{}", "7"):
        _last_mode._state_file().write_text(content)
        assert last_mode() is None


def test_state_that_cannot_be_written_is_ignored(usb, monkeypatch, tmp_path):
    usb("2-3.2")
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "file"))
    remember("raw")
    assert last_mode() is None
