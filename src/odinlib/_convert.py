"""Turn the raw frames of OdinSensor into metres, RGB and matrices."""

from __future__ import annotations

import io

import numpy as np

#: Cloud coordinates arrive as integers in 0.1 mm.
CLOUD_UNIT_M = 1e-4


def _check(frame: dict | None, getter: str) -> dict:
    if frame is None:
        raise ValueError(f"no frame: {getter} returned None because none has arrived yet")
    return frame


def cloud_to_points(cloud: dict) -> tuple[np.ndarray, np.ndarray]:
    """(xyz, rgb) of a `get_cloud()` frame: xyz (n, 3) float32 in metres, rgb (n, 3) uint8.

    The points are in the Odin's map frame, Z up.
    """
    raw = np.asarray(_check(cloud, "get_cloud()")["xyzrgba"], dtype=np.int32)
    xyz = raw[:, :3].astype(np.float32) * np.float32(CLOUD_UNIT_M)
    rgb = (raw[:, 3:6] & 0xFF).astype(np.uint8)
    return xyz, rgb


def pose_to_matrix(odom: dict) -> np.ndarray:
    """4x4 matrix of a `get_odom()` / `get_odom_hf()` frame: sensor pose in the map frame (metres)."""
    x, y, z, w = (float(v) for v in _check(odom, "get_odom()")["quat_xyzw"])
    norm = np.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        x, y, z, w = 0.0, 0.0, 0.0, 1.0
    else:
        x, y, z, w = x / norm, y / norm, z / norm, w / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    matrix[:3, 3] = np.asarray(odom["pos"], dtype=float)
    return matrix


def decode_image(frame: dict) -> np.ndarray:
    """RGB image (height, width, 3) uint8 of a `get_rgb()` frame.

    JPEG frames need Pillow (`pip install pillow`); NV12 frames need nothing extra.
    """
    data = np.asarray(_check(frame, "get_rgb()")["data"], dtype=np.uint8)
    width, height = int(frame["width"]), int(frame["height"])
    if frame["is_jpeg"]:
        try:
            from PIL import Image
        except ImportError as exc:
            raise ImportError("decoding a JPEG frame needs Pillow: pip install pillow") from exc
        return np.asarray(Image.open(io.BytesIO(data.tobytes())).convert("RGB"))
    expected = width * height * 3 // 2
    if data.size != expected:
        raise ValueError(f"NV12 frame of {width}x{height} needs {expected} bytes, got {data.size}")
    return _nv12_to_rgb(data, width, height)


def _nv12_to_rgb(data: np.ndarray, width: int, height: int) -> np.ndarray:
    """NV12 to RGB, BT.601 limited range (the conversion of OpenCV's COLOR_YUV2RGB_NV12)."""
    y = data[: width * height].reshape(height, width).astype(np.float32)
    uv = data[width * height :].reshape(height // 2, width // 2, 2).astype(np.float32) - 128.0
    u = np.repeat(np.repeat(uv[..., 0], 2, axis=0), 2, axis=1)[:height, :width]
    v = np.repeat(np.repeat(uv[..., 1], 2, axis=0), 2, axis=1)[:height, :width]
    luma = 1.164 * (y - 16.0)
    rgb = np.stack(
        [luma + 1.596 * v, luma - 0.392 * u - 0.813 * v, luma + 2.017 * u], axis=-1
    )
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
