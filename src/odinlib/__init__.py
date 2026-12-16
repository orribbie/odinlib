"""odinlib — Python driver for the Manifold Odin 1, without ROS.

odinlib builds its bridge against several releases of Manifold's Odin SDK and
picks the one that matches your device's firmware.

    from odinlib import OdinSensor
    with OdinSensor() as odin:
        print(odin.get_odom())
"""

from ._convert import cloud_to_points, decode_image, pose_to_matrix
from ._detect import Detection, DetectionError, detect
from .imu import ImuRecorder
from ._sensor import OdinConnectionError, OdinSensor, OdinSessionError
from ._versions import (
    FirmwareUnknown,
    OdinError,
    SdkNotInstalled,
    SdkRelease,
    UnsupportedFirmware,
    installed_releases,
    releases,
    select_sdk,
)

__version__ = "0.1.2"

__all__ = [
    "OdinSensor",
    "ImuRecorder",
    "detect",
    "releases",
    "installed_releases",
    "select_sdk",
    "cloud_to_points",
    "pose_to_matrix",
    "decode_image",
    "SdkRelease",
    "Detection",
    "OdinError",
    "DetectionError",
    "FirmwareUnknown",
    "OdinConnectionError",
    "OdinSessionError",
    "SdkNotInstalled",
    "UnsupportedFirmware",
    "__version__",
]
