"""Command line: `odinlib info`, `odinlib detect` and `odinlib view`."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from ._detect import detect
from ._versions import (
    OdinError,
    SdkRelease,
    configured_firmware,
    format_firmware,
    installed_releases,
    releases,
    select_sdk,
)


def _firmware_range(index: int, all_releases: list[SdkRelease]) -> str:
    low = format_firmware(all_releases[index].min_firmware)
    if index + 1 < len(all_releases):
        return f"{low} up to {format_firmware(all_releases[index + 1].min_firmware)} (not included)"
    return f"{low} or newer"


def _info() -> int:
    everything = releases()
    installed = {sdk.id for sdk in installed_releases()}
    print(f"odinlib {__version__}")
    print("\nOdin SDK releases:")
    for index, sdk in enumerate(everything):
        mark = "installed" if sdk.id in installed else "not built"
        print(f"  {sdk.id:8s} {mark:10s} firmware {_firmware_range(index, everything)}")
    configured = configured_firmware()
    print()
    if not configured:
        print("Firmware: not known yet. Connect the Odin and run: odinlib detect")
        return 0
    firmware, source = configured
    try:
        print(f"Firmware: {firmware} (from {source}) -> SDK {select_sdk(firmware).id}")
    except OdinError as exc:
        print(f"Firmware: {firmware} (from {source}): {exc}")
        return 1
    return 0


def _detect(timeout: float, save: bool) -> int:
    print("Looking for the Odin (close other programs that use it)...")
    try:
        found = detect(timeout=timeout, save=save)
    except OdinError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    print(f"\nOdin firmware {found.firmware}  (model {found.model or '?'})")
    for part in ("kernel", "mcu", "soc", "daemon", "slam"):
        print(f"  {part:7s} {format_firmware(tuple(found.versions[part]))}")
    print(f"Odin SDK to use: {found.sdk.id}")
    if save:
        from ._versions import config_file
        print(f"Saved to {config_file()}; OdinSensor uses it from now on.")
    return 0


def _view(args: argparse.Namespace) -> int:
    try:
        from .viewer import view
    except ImportError as exc:
        print(f"odinlib view needs viser and Pillow: pip install viser pillow\n({exc})", file=sys.stderr)
        return 1
    try:
        view(port=args.port, host=args.host, voxel=args.voxel, max_range=args.max_range)
    except OdinError as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="odinlib", description="Manifold Odin 1 driver")
    parser.add_argument("--version", action="version", version=f"odinlib {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="show the SDK releases this installation supports and the one in use")
    probe = commands.add_parser("detect", help="read the Odin's firmware and remember which SDK to use")
    probe.add_argument("--timeout", type=float, default=8.0, help="seconds to wait for the device (default 8)")
    probe.add_argument("--no-save", action="store_true", help="only report, do not remember the firmware")
    show = commands.add_parser("view", help="show the Odin live in the browser (SLAM mode)")
    show.add_argument("--port", type=int, default=8080, help="web port (default 8080)")
    show.add_argument("--host", default="0.0.0.0",
                      help="address to serve on (default 0.0.0.0, the whole network; 127.0.0.1 for this computer only)")
    show.add_argument("--voxel", type=float, default=0.03, help="resolution of the map in metres (default 0.03)")
    show.add_argument("--max-range", type=float, default=8.0, help="ignore points farther away, in metres (default 8)")
    args = parser.parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "view":
        return _view(args)
    return _detect(args.timeout, save=not args.no_save)


if __name__ == "__main__":
    raise SystemExit(main())
