"""The browser view against a stand-in Odin. Needs viser; skipped without it."""

import os
import signal
import socket
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("viser")
pytest.importorskip("PIL")

from fake_odin import FakeOdin  # noqa: E402

import odinlib.viewer as viewer_module  # noqa: E402
from odinlib.viewer import OdinViewer, VoxelMap, thumbnail  # noqa: E402


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def open_viewer():
    """Returns open(fake) -> (viewer, run); run(seconds) lets that much time pass."""
    viewers = []

    def start(fake, **options):
        viewer = OdinViewer(fake, port=free_port(), host="127.0.0.1", **options)
        viewers.append(viewer)
        begin = viewer._started

        def run(seconds, step=0.25):
            for _ in range(int(seconds / step)):
                fake.time += step
                viewer._clock = lambda: begin + fake.time
                viewer.update()

        return viewer, run

    yield start
    for viewer in viewers:
        viewer.server.stop()


def test_voxel_map_keeps_one_point_per_cube():
    voxels = VoxelMap(0.1)
    xyz = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [-0.01, 0.02, 0.03], [5.0, -7.0, 2.0]], np.float32)
    rgb = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], np.uint8)
    points, colours = voxels.add(xyz, rgb)
    assert len(voxels) == len(points) == 3 and sorted(colours[:, 0].tolist()) == [1, 3, 4]
    points, colours = voxels.add(xyz + 0.001, rgb)
    assert len(points) == 0 and len(voxels) == 3
    points, colours = voxels.add(np.array([[1.0, 1.0, 1.0], [0.05, 0.05, 0.05]], np.float32), rgb[:2])
    assert points.tolist() == [[1.0, 1.0, 1.0]] and len(voxels) == 4
    assert np.all(np.diff(voxels._cells) > 0)


def test_voxel_map_stops_at_its_limit():
    voxels = VoxelMap(0.1, limit=5)
    xyz = np.arange(24, dtype=np.float32).reshape(8, 3)
    assert len(voxels.add(xyz, np.zeros((8, 3), np.uint8))[0]) == 5
    assert len(voxels.add(xyz + 100, np.zeros((8, 3), np.uint8))[0]) == 0 and len(voxels) == 5


@pytest.mark.parametrize("jpeg", [True, False])
def test_thumbnail(jpeg):
    fake = FakeOdin(jpeg=jpeg)
    fake.time = 1.0
    image = thumbnail(fake.get_rgb(), 640)
    assert image.dtype == np.uint8 and image.shape[2] == 3 and 400 < image.shape[1] <= 640
    assert abs(image.shape[1] / image.shape[0] - 1600 / 1296) < 0.02


def test_shows_pose_cloud_map_image_and_rates(open_viewer):
    fake = FakeOdin()
    viewer, run = open_viewer(fake)
    run(8)
    assert len(viewer._map) > 20_000 and viewer._chunks and viewer._cloud is not None
    assert len(viewer._path) > 10
    assert np.allclose(viewer._frame.position, fake.position())
    assert viewer._image.image.shape[1] <= 640
    text = viewer._status.content
    assert "firmware 0.12.0, SDK 0.12.0" in text and "| Pose | 10.0 |" in text and "| IMU | 400.0 |" in text
    assert "covered" not in text and "No pose" not in text
    shown = sum(len(chunk[1]) for chunk in viewer._chunks) + sum(len(p) for p, _ in viewer._pending)
    assert shown == len(viewer._map)


def test_controls(open_viewer):
    viewer, run = open_viewer(FakeOdin())
    run(3)
    viewer._show_map.value = False
    viewer._size.value = 0.01
    viewer._apply_settings()
    assert all(not chunk[0].visible and chunk[0].point_size == 0.01 for chunk in viewer._chunks)
    viewer._build_map.value = False
    before = len(viewer._map)
    run(3)
    assert len(viewer._map) == before
    viewer._clear = True
    run(1)
    assert len(viewer._map) == 0 and not viewer._chunks and len(viewer._path) < 10
    viewer._build_map.value = True
    run(2)
    assert len(viewer._map) > 0


def test_small_chunks_are_put_together(open_viewer):
    viewer, run = open_viewer(FakeOdin())
    rng = np.random.default_rng(0)
    for index in range(60):
        points = rng.random((100, 3)).astype(np.float32) + (0, 0, 5 * index)
        viewer._pending.append(viewer._map.add(points, np.zeros((100, 3), np.uint8)))
        viewer._update_map()
    assert len(viewer._chunks) <= 21
    assert sum(len(chunk[1]) for chunk in viewer._chunks) == len(viewer._map)


@pytest.mark.parametrize("options, text", [
    ({"clouds": False}, "the sensor is covered"),
    ({"poses": False}, "No pose"),
])
def test_missing_streams_are_explained(open_viewer, options, text):
    viewer, run = open_viewer(FakeOdin(**options))
    run(4)
    assert text not in viewer._status.content        # not before it had time to start
    run(3)
    assert text in viewer._status.content


def test_disconnected_odin_is_explained(open_viewer):
    fake = FakeOdin()
    viewer, run = open_viewer(fake)
    run(2)
    fake.is_connected = False
    run(2)
    assert "The Odin was disconnected." in viewer._status.content


def test_command_runs_until_ctrl_c(tmp_path):
    code = f"""
        import signal, sys, time
        signal.signal(signal.SIGINT, signal.default_int_handler)
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        import odinlib.viewer, odinlib.cli
        from fake_odin import FakeOdin
        class Sensor(FakeOdin):
            begin = time.time()
            time = property(lambda self: time.time() - self.begin, lambda self, value: None)
            def __enter__(self): return self
            def __exit__(self, *exc): print("STOPPED", flush=True)
        odinlib.viewer.OdinSensor = Sensor
        sys.exit(odinlib.cli.main(["view", "--host", "127.0.0.1", "--port", "{free_port()}"]))
    """
    process = subprocess.Popen([sys.executable, "-u", "-c", textwrap.dedent(code)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    output = ""
    while "Ctrl-C to stop" not in output:
        line = process.stdout.readline()
        assert line, output
        output += line
    process.send_signal(signal.SIGINT)
    rest, _ = process.communicate(timeout=30)
    assert process.returncode == 0 and "STOPPED" in rest and "Traceback" not in rest, rest


def test_command_without_viser(monkeypatch, capsys):
    from odinlib import cli
    monkeypatch.setitem(sys.modules, "odinlib.viewer", None)
    assert cli.main(["view"]) == 1
    assert "pip install viser" in capsys.readouterr().err


def test_command_reports_a_missing_odin(monkeypatch, capsys):
    from odinlib import OdinConnectionError, cli

    class Sensor:
        def __enter__(self):
            raise OdinConnectionError("The Odin did not connect in time.")

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(viewer_module, "OdinSensor", Sensor)
    assert cli.main(["view"]) == 1
    assert "did not connect in time" in capsys.readouterr().err
