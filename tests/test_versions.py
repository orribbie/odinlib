import pytest

from odinlib import _versions as versions
from odinlib._versions import (
    SdkNotInstalled,
    UnsupportedFirmware,
    configured_firmware,
    format_firmware,
    parse_firmware,
    releases,
    save_firmware,
    saved_firmware,
    select_sdk,
)

ALL = [sdk.id for sdk in releases()]


@pytest.mark.parametrize("text, expected", [
    ("0.12.0", (0, 12, 0)), ("v0.12.0", (0, 12, 0)), (" V0.12 ", (0, 12, 0)),
    ("1", (1, 0, 0)), ("0.12.0-rc1", (0, 12, 0)), ("0.11.11", (0, 11, 11)),
])
def test_parse_firmware(text, expected):
    assert parse_firmware(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "v", "-1.0"])
def test_parse_firmware_rejects(text):
    with pytest.raises(ValueError):
        parse_firmware(text)


def test_format_firmware():
    assert format_firmware((0, 12, 0)) == "0.12.0"


def test_release_list_is_the_supported_set():
    assert ALL == ["0.10.5", "0.12.0", "0.14.0", "0.14.5"]
    mins = [sdk.min_firmware for sdk in releases()]
    assert mins == sorted(mins)


@pytest.mark.parametrize("firmware, sdk", [
    ("0.10.0", "0.10.5"), ("0.11.11", "0.10.5"), ("0.11.99", "0.10.5"),
    ("0.12.0", "0.12.0"), ("0.12.9", "0.12.0"),
    ("0.13.0", "0.14.0"), ("0.13.1", "0.14.0"),
    ("0.14.0", "0.14.5"), ("0.14.5", "0.14.5"), ("0.20.3", "0.14.5"), ("1.0.0", "0.14.5"),
])
def test_select_sdk(firmware, sdk):
    everything = releases()
    assert select_sdk(firmware, installed=everything).id == sdk


def test_older_firmware_is_refused_with_advice():
    with pytest.raises(UnsupportedFirmware, match="Update the Odin's firmware"):
        select_sdk("0.9.9", installed=releases())


def test_missing_sdk_is_reported_not_replaced():
    only_new = [sdk for sdk in releases() if sdk.id == "0.14.5"]
    with pytest.raises(SdkNotInstalled, match="0.12.0"):
        select_sdk("0.12.0", installed=only_new)


def test_saved_firmware_round_trip(tmp_path):
    assert saved_firmware() is None
    path = save_firmware("v0.12")
    assert path.read_text() == "0.12.0\n"
    assert saved_firmware() == "0.12.0"


def test_configuration_order(monkeypatch):
    assert configured_firmware() is None
    save_firmware("0.12.0")
    assert configured_firmware()[0] == "0.12.0"
    monkeypatch.setenv("ODINLIB_FIRMWARE", "0.13.1")
    firmware, source = configured_firmware()
    assert firmware == "0.13.1" and source == "ODINLIB_FIRMWARE"
    assert configured_firmware("0.14.0") == ("0.14.0", "argument")


def test_manifest_is_pinned():
    for sdk in versions._manifest()["sdks"]:
        assert len(sdk["commit"]) == 40
        assert sorted(sdk["sha256"]) == [
            "include/lidar_api.h", "include/lidar_api_type.h",
            "lib/liblydHostApi_amd.a", "lib/liblydHostApi_arm.a",
        ]
        assert all(len(value) == 64 for value in sdk["sha256"].values())
