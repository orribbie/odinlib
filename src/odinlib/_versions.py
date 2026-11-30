"""Odin firmware versions and the Manifold SDK release that fits each one.

Manifold ships the Odin host SDK as a closed library per release, and each
release needs a minimum firmware on the device. odinlib builds its bridge once
per SDK release and picks the newest one the firmware supports. The list, with
the exact commit and checksums, is in sdk_manifest.json.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path


class OdinError(Exception):
    """Base class of every error raised by odinlib."""


class UnsupportedFirmware(OdinError):
    """No SDK release supports this firmware."""


class SdkNotInstalled(OdinError):
    """The SDK release that fits is not built into this installation."""


class FirmwareUnknown(OdinError):
    """The device firmware is not configured and could not be detected."""


_VERSION = re.compile(r"^\s*[vV]?(\d+)(?:\.(\d+))?(?:\.(\d+))?")


def parse_firmware(text: str) -> tuple[int, int, int]:
    """"v0.12.0", "0.12" or "0.12.0-rc1" -> (0, 12, 0)."""
    match = _VERSION.match(str(text))
    if not match:
        raise ValueError(f"not a firmware version: {text!r} (expected something like 0.12.0)")
    return tuple(int(part or 0) for part in match.groups())  # type: ignore[return-value]


def format_firmware(version: tuple[int, int, int]) -> str:
    return ".".join(str(part) for part in version)


@dataclass(frozen=True)
class SdkRelease:
    """One Manifold Odin SDK release that odinlib can be built against."""

    id: str
    tag: str
    commit: str
    min_firmware: tuple[int, int, int]
    note: str

    @property
    def module(self) -> str:
        """Name of the extension module holding this SDK's bridge."""
        return "_sdk_" + self.id.replace(".", "_")

    @property
    def installed(self) -> bool:
        return importlib.util.find_spec(f"odinlib.{self.module}") is not None


def _manifest() -> dict:
    return json.loads(resources.files("odinlib").joinpath("sdk_manifest.json").read_text())


def releases() -> list[SdkRelease]:
    """Every SDK release odinlib knows, oldest firmware first."""
    out = [
        SdkRelease(
            id=sdk["id"],
            tag=sdk["tag"],
            commit=sdk["commit"],
            min_firmware=parse_firmware(sdk["min_firmware"]),
            note=sdk["note"],
        )
        for sdk in _manifest()["sdks"]
    ]
    return sorted(out, key=lambda sdk: sdk.min_firmware)


def installed_releases() -> list[SdkRelease]:
    """The SDK releases built into this installation, oldest firmware first."""
    return [sdk for sdk in releases() if sdk.installed]


def release_by_id(sdk_id: str) -> SdkRelease:
    for sdk in releases():
        if sdk.id == sdk_id:
            return sdk
    known = ", ".join(sdk.id for sdk in releases())
    raise ValueError(f"unknown SDK release {sdk_id!r}; known: {known}")


def select_sdk(firmware: str, installed: list[SdkRelease] | None = None) -> SdkRelease:
    """The newest SDK release whose minimum firmware this device satisfies."""
    version = parse_firmware(firmware)
    everything = releases()
    fitting = [sdk for sdk in everything if sdk.min_firmware <= version]
    if not fitting:
        oldest = everything[0]
        raise UnsupportedFirmware(
            f"Odin firmware {format_firmware(version)} is older than {format_firmware(oldest.min_firmware)}, "
            f"the oldest firmware odinlib supports. Update the Odin's firmware with Manifold's tool."
        )
    best = fitting[-1]
    available = installed_releases() if installed is None else installed
    if best not in available:
        raise SdkNotInstalled(
            f"Firmware {format_firmware(version)} needs the Odin SDK {best.id}, which is not built into this "
            f"installation (it has: {', '.join(s.id for s in available) or 'none'}). Reinstall without "
            f"ODINLIB_SDKS, or with {best.id} in it."
        )
    return best


# ---------------------------------------------------------------- settings

def config_file() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "odinlib" / "firmware"


def saved_firmware() -> str | None:
    """Firmware written by `odinlib detect`, or None."""
    try:
        text = config_file().read_text().strip()
    except OSError:
        return None
    return text or None


def save_firmware(firmware: str) -> Path:
    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_firmware(parse_firmware(firmware)) + "\n")
    return path


def configured_firmware(explicit: str | None = None) -> tuple[str, str] | None:
    """(firmware, where it came from), from the argument, $ODINLIB_FIRMWARE or the
    file `odinlib detect` writes, in that order. None if none is set."""
    if explicit:
        return explicit, "argument"
    env = os.environ.get("ODINLIB_FIRMWARE")
    if env:
        return env, "ODINLIB_FIRMWARE"
    saved = saved_firmware()
    if saved:
        return saved, str(config_file())
    return None
