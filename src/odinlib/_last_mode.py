"""The mode the Odin was last used in since it was plugged in.

After a raw-mode session, firmware 0.12.0 cannot run SLAM until it is
power-cycled: a SLAM session connects but delivers no cloud and no odometry, and
stopping it hangs the device. odinlib therefore remembers the mode of the last
session, together with the USB address the Odin had: it gets a new address each
time it is plugged in or power-cycled.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_USB_ID = ("2207", "0019")


def _state_file() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "odinlib" / "last_session.json"


def _text(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def usb_address(
    devices: Path = Path("/sys/bus/usb/devices"),
    boot_id: Path = Path("/proc/sys/kernel/random/boot_id"),
) -> str | None:
    """USB address of the attached Odin, unique since this computer started; None if it is not attached."""
    try:
        candidates = sorted(devices.iterdir())
    except OSError:
        return None
    for device in candidates:
        if (_text(device / "idVendor"), _text(device / "idProduct")) == _USB_ID:
            return f"{_text(boot_id)}:{_text(device / 'busnum')}:{_text(device / 'devnum')}"
    return None


def remember(mode: str) -> None:
    """Note that the attached Odin was used in this mode."""
    address = usb_address()
    if address is None:
        return
    path = _state_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mode": mode, "device": address}))
    except OSError:
        pass        # only used to explain a problem early


def last_mode() -> str | None:
    """Mode the attached Odin was last used in from this account; None if unknown or plugged in since."""
    try:
        last = json.loads(_text(_state_file()))
        return last["mode"] if last["device"] == usb_address() else None
    except (ValueError, KeyError, TypeError):
        return None
