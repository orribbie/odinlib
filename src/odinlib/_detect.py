"""Ask the Odin which firmware it runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable

from ._versions import (
    OdinError,
    SdkNotInstalled,
    SdkRelease,
    format_firmware,
    installed_releases,
    save_firmware,
    select_sdk,
)

_UDEV_RULE = 'SUBSYSTEM=="usb", ATTRS{idVendor}=="2207", MODE="0666"'


class DetectionError(OdinError):
    """The firmware could not be read. `stage` says at which step."""

    def __init__(self, message: str, stage: str):
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class Detection:
    """What the Odin reported, and the SDK release to use with it."""

    firmware: str
    sdk: SdkRelease
    versions: dict
    serial: str
    model: str
    probed_with: str


def _explain(stage: str, code: int, sdk: SdkRelease, timeout: float, output: str) -> str:
    if stage == "attach":
        return (
            f"No Odin found within {timeout:.0f} s. Check that it is powered and on a USB 3.0 port and cable "
            f"(`lsusb -d 2207:` should list it), that no other program is using it, and that the udev rule is "
            f"installed (see 'USB permission' in the README): {_UDEV_RULE}"
        )
    if stage == "busy":
        return (
            "The Odin is streaming to another program. Stop it and try again. If no program uses the Odin, "
            "one was killed while it was streaming: power-cycle the Odin."
        )
    if stage == "process":
        return "This process is already using the Odin. Run `odinlib detect` on its own."
    if stage == "init":
        return f"The Odin SDK {sdk.id} could not start (code {code})."
    if stage == "create":
        return f"The Odin SDK {sdk.id} could not open the device (code {code})."
    if stage == "version":
        return f"The Odin did not report its firmware to SDK {sdk.id} (code {code})."
    if stage == "crash":
        return f"The probe with SDK {sdk.id} crashed (exit code {code}). {output.strip()[-400:]}"
    if stage == "timeout":
        return f"The probe with SDK {sdk.id} did not finish in time."
    return f"Reading the firmware with SDK {sdk.id} failed at step '{stage}' (code {code})."


def _run_probe(sdk: SdkRelease, timeout: float) -> dict:
    """Run odinlib._probe in a subprocess; returns its result dictionary, or
    one with ok=False and stage crash/timeout if it did not produce any."""
    with tempfile.TemporaryDirectory(prefix="odinlib-") as directory:
        out = os.path.join(directory, "result.json")
        command = [sys.executable, "-m", "odinlib._probe", "--sdk", sdk.id, "--out", out, "--timeout", str(timeout)]
        try:
            done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=timeout + 10)
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "timeout", "code": 0}
        try:
            with open(out) as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return {"ok": False, "stage": "crash", "code": done.returncode, "output": done.stdout + done.stderr}


def detect(
    timeout: float = 8.0,
    save: bool = False,
    run_probe: Callable[[SdkRelease, float], dict] | None = None,
) -> Detection:
    """Read the attached Odin's firmware and pick the SDK release for it.

    Tries the installed SDK releases newest first, each in a process of its
    own, until one can read the firmware. Nothing is streamed and the device is
    not opened for anything else. Stop other programs that use the Odin first.

    With `save=True` the firmware is written to the file that OdinSensor reads.
    """
    run = run_probe or _run_probe
    candidates = list(reversed(installed_releases()))
    if not candidates:
        raise SdkNotInstalled("odinlib was installed without any SDK release.")
    failures: list[str] = []
    missing_device = 0
    for sdk in candidates:
        result = run(sdk, timeout)
        if result.get("ok"):
            firmware = format_firmware(tuple(result["versions"]["soc"]))
            chosen = select_sdk(firmware)
            if save:
                save_firmware(firmware)
            return Detection(
                firmware=firmware,
                sdk=chosen,
                versions=result["versions"],
                serial=result.get("serial", ""),
                model=result.get("model", ""),
                probed_with=sdk.id,
            )
        stage = result.get("stage", "unknown")
        message = _explain(stage, result.get("code", 0), sdk, timeout, result.get("output", ""))
        if stage in ("busy", "process"):
            raise DetectionError(message, stage)
        if stage == "attach":
            # A missing device looks the same with every SDK; confirm once and stop.
            missing_device += 1
            if missing_device >= 2 or len(candidates) == 1:
                raise DetectionError(message, stage)
            continue
        failures.append(message)
    raise DetectionError(
        "No installed SDK release could read the Odin's firmware. " + " ".join(failures), "version"
    )
