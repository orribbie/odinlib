"""Command line: `odinlib info`, `odinlib detect`, `odinlib view` and `odinlib record-imu`."""

from __future__ import annotations

import argparse
import sys
import time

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
        view(port=args.port, host=args.host, map_mode=args.map_mode, relocalization_map=args.relocalization_map,
             voxel=args.voxel, max_range=args.max_range, min_hits=args.min_hits, dynamic=args.dynamic,
             trail_ttl=args.trail_ttl, point_shape=args.point_shape, point_scale=args.point_scale,
             save_dir=args.save_dir)
    except (OdinError, FileNotFoundError) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    return 0


def _record_imu(args: argparse.Namespace) -> int:
    from .imu import record_imu
    try:
        record_imu(args.output, args.seconds)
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
    show.add_argument("--voxel", type=float, default=0.04, help="resolution of the map in metres (default 0.04)")
    show.add_argument("--save-dir", default="maps", help="folder that maps are saved in (default maps)")
    show.add_argument("--map-mode", type=int, default=1, choices=(0, 1, 2),
                      help="SLAM on the Odin: 0 odometry, 1 mapping with loop closure (default), 2 relocalization")
    show.add_argument("--relocalization-map", metavar="FILE", help="saved device map to localize in (sets mode 2)")
    start = show.add_argument_group("initial values of the controls")
    start.add_argument("--max-range", type=float, default=5.0, help="metres (default 5)")
    start.add_argument("--min-hits", type=int, default=2, help="frames that must hit a voxel (default 2)")
    start.add_argument("--no-dynamic", dest="dynamic", action="store_false", help="keep what has moved")
    start.add_argument("--trail-ttl", type=float, default=2.0, help="seconds until a trail vanishes (default 2)")
    start.add_argument("--point-shape", default="square", choices=("square", "circle", "rounded", "diamond", "sparkle"))
    start.add_argument("--point-scale", type=float, default=1.2, help="point size in voxels (default 1.2)")
    imu = commands.add_parser("record-imu", help="record every IMU sample (about 400 Hz) to a CSV file")
    imu.add_argument("-o", "--output", default=time.strftime("imu_%Y%m%d-%H%M%S.csv"),
                     help="file to write (default imu_<date>-<time>.csv)")
    imu.add_argument("-d", "--seconds", type=float, default=0.0, help="how long; 0 (default) until Ctrl-C")
    args = parser.parse_args(argv)
    if args.command == "info":
        return _info()
    if args.command == "record-imu":
        return _record_imu(args)
    if args.command == "view":
        return _view(args)
    return _detect(args.timeout, save=not args.no_save)


if __name__ == "__main__":
    raise SystemExit(main())
