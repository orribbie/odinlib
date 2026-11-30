"""Print the Odin's pose and camera/cloud rates once per second.

    python examples/print_pose.py
"""

import time

from odinlib import OdinSensor


def main() -> None:
    with OdinSensor() as odin:
        print(f"connected, SDK {odin.sdk}. Ctrl-C to stop.")
        while True:
            time.sleep(1.0)
            pose = odin.get_odom()
            counts = odin.counts()
            if pose is None:
                print("no pose yet", counts)
                continue
            x, y, z = pose["pos"]
            print(f"pos ({x:+.2f}, {y:+.2f}, {z:+.2f}) m   frames: {counts}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
