"""Read the Odin's firmware with one SDK release, in a process of its own.

    python -m odinlib._probe --sdk 0.12.0 --out result.json --timeout 8

Manifold's SDK is closed code that starts threads and may hang or crash when it
meets a firmware it does not know. odinlib therefore never runs it inside the
caller's process: odinlib.detect starts this module instead and reads the
result from the file given by --out.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile

from ._versions import release_by_id


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="odinlib._probe")
    parser.add_argument("--sdk", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=float, default=8.0)
    args = parser.parse_args(argv)

    module = importlib.import_module("odinlib." + release_by_id(args.sdk).module)
    result = dict(module.probe_firmware(args.timeout))

    directory = os.path.dirname(os.path.abspath(args.out))
    fd, partial = tempfile.mkstemp(dir=directory)
    with os.fdopen(fd, "w") as handle:
        json.dump(result, handle)
    os.replace(partial, args.out)
    sys.stdout.flush()
    sys.stderr.flush()
    # Leave without running the SDK's exit destructors: they are known to crash,
    # and after a timed-out probe some SDK threads are still running.
    os._exit(0 if result.get("ok") else 3)


if __name__ == "__main__":
    main()
