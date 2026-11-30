import numpy as np
import pytest

from odinlib import cloud_to_points, decode_image, pose_to_matrix


def test_cloud_to_points():
    raw = np.array([[10000, -20000, 30000, 255, 128, 1, 255], [0, 5, -10, -1, 300, 7, 0]], dtype=np.int32)
    xyz, rgb = cloud_to_points({"xyzrgba": raw, "n": 2})
    assert xyz.dtype == np.float32 and rgb.dtype == np.uint8
    np.testing.assert_allclose(xyz[0], [1.0, -2.0, 3.0], atol=1e-6)
    np.testing.assert_allclose(xyz[1], [0.0, 0.0005, -0.001], atol=1e-6)
    assert rgb[0].tolist() == [255, 128, 1]
    assert rgb[1].tolist() == [255, 44, 7]          # only the low byte counts


def test_pose_to_matrix_identity_and_rotation():
    identity = {"quat_xyzw": [0, 0, 0, 1], "pos": [1, 2, 3]}
    matrix = pose_to_matrix(identity)
    np.testing.assert_allclose(matrix[:3, :3], np.eye(3))
    assert matrix[:3, 3].tolist() == [1, 2, 3]
    half = np.sqrt(0.5)
    quarter_turn = {"quat_xyzw": [0, 0, half, half], "pos": [0, 0, 0]}     # +90 degrees about Z
    np.testing.assert_allclose(pose_to_matrix(quarter_turn)[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)


def test_pose_to_matrix_normalizes_and_survives_zero():
    scaled = {"quat_xyzw": [0, 0, 0, 2.0], "pos": [0, 0, 0]}
    np.testing.assert_allclose(pose_to_matrix(scaled)[:3, :3], np.eye(3))
    zero = {"quat_xyzw": [0, 0, 0, 0], "pos": [0, 0, 0]}
    np.testing.assert_allclose(pose_to_matrix(zero)[:3, :3], np.eye(3))


def test_nv12_grey_black_white():
    width, height = 4, 2
    for y_value, expected in ((128, 130), (16, 0), (235, 255)):
        data = np.concatenate([np.full(width * height, y_value, np.uint8), np.full(width * height // 2, 128, np.uint8)])
        rgb = decode_image({"data": data, "width": width, "height": height, "is_jpeg": False})
        assert rgb.shape == (height, width, 3)
        assert np.all(np.abs(rgb.astype(int) - expected) <= 2)


def test_nv12_red_is_red():
    width, height = 2, 2
    y, u, v = 81, 90, 240            # BT.601 red
    data = np.concatenate([np.full(4, y, np.uint8), np.array([u, v], np.uint8)])
    rgb = decode_image({"data": data, "width": width, "height": height, "is_jpeg": False})
    assert rgb[0, 0, 0] > 240 and rgb[0, 0, 1] < 15 and rgb[0, 0, 2] < 15


def test_nv12_wrong_size_is_rejected():
    with pytest.raises(ValueError, match="bytes"):
        decode_image({"data": np.zeros(10, np.uint8), "width": 4, "height": 4, "is_jpeg": False})


def test_jpeg_round_trip():
    image = pytest.importorskip("PIL.Image")
    import io
    source = np.zeros((16, 24, 3), np.uint8)
    source[..., 0] = 200
    buffer = io.BytesIO()
    image.fromarray(source).save(buffer, "JPEG", quality=95)
    frame = {"data": np.frombuffer(buffer.getvalue(), np.uint8), "width": 24, "height": 16, "is_jpeg": True}
    rgb = decode_image(frame)
    assert rgb.shape == (16, 24, 3) and abs(int(rgb[8, 8, 0]) - 200) < 8


@pytest.mark.parametrize("helper, getter", [
    (cloud_to_points, "get_cloud"), (pose_to_matrix, "get_odom"), (decode_image, "get_rgb"),
])
def test_missing_frame_is_explained(helper, getter):
    with pytest.raises(ValueError, match=rf"{getter}\(\) returned None"):
        helper(None)
