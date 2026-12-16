"""Record the Odin's raw IMU (accel + gyro, about 400 Hz) to a CSV file.

    python examples/record_imu.py                    # -> imu_YYYYmmdd-HHMMSS.csv
    python examples/record_imu.py -o run1.csv -d 60  # 60 s into run1.csv

Ctrl-C stops. Every sample is written, at the Odin's own rate: odinlib keeps them
all (OdinSensor.take_imu), so none are lost to polling. Columns: device_ts (ns, the
Odin's clock), host_time_s (arrival here), ax ay az (m/s²), gx gy gz (rad/s).
`odinlib record-imu` does the same.
"""

import argparse
import time

from odinlib import ImuRecorder, OdinSensor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", default=time.strftime("imu_%Y%m%d-%H%M%S.csv"))
    ap.add_argument("-d", "--duration", type=float, default=0, help="seconds, 0 = until Ctrl-C")
    args = ap.parse_args()

    with OdinSensor() as odin, ImuRecorder(odin, args.out) as imu:
        print(f"connected, SDK {odin.sdk}. Recording IMU to {args.out}. Ctrl-C to stop.")
        t0 = time.monotonic()
        try:
            while not args.duration or time.monotonic() - t0 < args.duration:
                time.sleep(1.0)
                print(f"{time.monotonic() - t0:6.1f} s  written {imu.written}  ({imu.rate:.0f} Hz)  "
                      f"missing {imu.missing}")
        except KeyboardInterrupt:
            pass
    print(f"saved {imu.written} samples to {args.out}")


if __name__ == "__main__":
    main()
