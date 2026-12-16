"""The browser view against a stand-in Odin. Needs viser; skipped without it."""

import os
import signal
import socket
import subprocess
import sys
import textwrap
import time

import numpy as np
import pytest

pytest.importorskip("viser")
pytest.importorskip("PIL")

from fake_odin import PERSON, FakeOdin  # noqa: E402

import odinlib.viewer as viewer_module  # noqa: E402
from odinlib.viewer import POINT_SHAPES, OdinViewer, seconds, thumbnail, write_ply  # noqa: E402


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def open_viewer(tmp_path):
    """Returns open(fake) -> (viewer, run); run(seconds) lets that much time pass."""
    viewers = []

    def start(fake, **options):
        viewer = OdinViewer(fake, port=free_port(), host="127.0.0.1", save_dir=str(tmp_path / "maps"), **options)
        viewers.append(viewer)
        begin = viewer._started

        def run(duration, step=0.1):
            for _ in range(round(duration / step)):
                fake.time += step
                viewer._clock = lambda: begin + fake.time
                viewer.update()

        return viewer, run

    yield start
    for viewer in viewers:
        viewer.server.stop()


def person_points(viewer) -> np.ndarray:
    """The person in the map, above the ankles: there the floor is too close behind to clear them."""
    xyz, rgb = viewer._map.points()
    return xyz[(rgb == PERSON).all(axis=1) & (xyz[:, 2] > -1.2)]


# ------------------------------------------------------------------- helpers

@pytest.mark.parametrize("jpeg", [True, False])
def test_thumbnail(jpeg):
    fake = FakeOdin(jpeg=jpeg)
    fake.time = 1.0
    image = thumbnail(fake.get_rgb(), 640)
    assert image.dtype == np.uint8 and image.shape[2] == 3 and 400 < image.shape[1] <= 640
    assert abs(image.shape[1] / image.shape[0] - 1600 / 1296) < 0.02


def test_seconds():
    assert seconds(1_700_000_000_500_000_000) == 1_700_000_000.5
    assert seconds(1_700_000_000_500) == 1_700_000.0005      # us since the device started
    assert seconds(12) == 12.0


def test_write_ply(tmp_path):
    xyz = np.array([[1.5, -2.0, 0.25], [0.0, 0.5, 9.0]], np.float32)
    rgb = np.array([[255, 0, 10], [1, 2, 3]], np.uint8)
    write_ply(str(tmp_path / "map.ply"), xyz, rgb)
    header, body = (tmp_path / "map.ply").read_bytes().split(b"end_header\n")
    assert b"element vertex 2" in header and len(body) == 2 * 15
    vertices = np.frombuffer(body, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    assert np.array_equal(vertices["xyz"], xyz) and np.array_equal(vertices["rgb"], rgb)


# ---------------------------------------------------------------------- view

def test_shows_pose_map_image_and_rates(open_viewer):
    fake = FakeOdin()
    viewer, run = open_viewer(fake)
    run(8)
    assert len(viewer._map) > 8_000 and len(viewer._blocks) > 4
    assert len(viewer._path) > 10
    assert np.allclose(viewer._frame.position, fake.position())
    assert viewer._image.image.shape[1] <= 640
    text = viewer._status.content
    assert "firmware 0.12.0, SDK 0.12.0" in text and "| Pose | 10.0 |" in text and "| IMU | 400.0 |" in text
    assert "covered" not in text and "No pose" not in text
    run(1)
    viewer._update_map()
    shown = sum(len(handle.points) for handle in viewer._blocks.values())
    assert shown == len(viewer._map)                     # the browser has what the map has


def test_a_person_leaves_no_trail(open_viewer):
    fake = FakeOdin(person=True, turning=False)
    viewer, run = open_viewer(fake, max_range=8.0)
    run(4.5)
    points = person_points(viewer)
    assert len(points) > 100                             # the person is in the map ...
    assert np.ptp(points[:, 1]) < 1.0                    # ... where it is now, not where it walked (1.8 m)
    run(4)                                               # left after 5 s
    assert len(person_points(viewer)) < 10
    assert viewer._map.carved_total > 1000


def test_without_dynamic_removal_the_trail_stays(open_viewer):
    fake = FakeOdin(person=True, turning=False)
    viewer, run = open_viewer(fake, max_range=8.0, dynamic=False)
    run(6)
    points = person_points(viewer)
    assert len(points) > 1000 and np.ptp(points[:, 1]) > 2.0
    assert viewer._map.carved_total == viewer._map.decayed_total == 0
    viewer._dynamic.value = True
    run(4)
    assert len(person_points(viewer)) < 0.1 * len(points)


def test_a_still_room_is_not_carved(open_viewer):
    viewer, run = open_viewer(FakeOdin(turning=False))
    run(4)
    before = len(viewer._map)
    run(6)
    assert viewer._map.carved_total < 0.02 * before and len(viewer._map) > 0.97 * before


def test_removed_points_flash(open_viewer):
    fake = FakeOdin(person=True, turning=False)
    viewer, run = open_viewer(fake, max_range=8.0)
    run(3)
    assert viewer._flash is None                         # off at first
    viewer._show_removed.value = True
    run(1)
    assert viewer._flash is not None and len(viewer._flash.points) > 0
    run(8)
    assert viewer._flash is None                         # the person has left


# ------------------------------------------------------------------ controls

def test_appearance(open_viewer):
    viewer, run = open_viewer(FakeOdin(turning=False))
    run(2)
    for shape in POINT_SHAPES:
        viewer._shape.value = shape
        viewer._size.value = 2.0
        viewer._flat.value = shape == "circle"
        viewer._requests.add("style")
        run(0.1)
        for handle in viewer._blocks.values():
            assert handle.point_shape == shape and abs(handle.point_size - 0.08) < 1e-6
            # (viser 1.0.30 sends the shading, but does not read it back)
            assert handle._impl.props.point_shading == ("flat" if shape == "circle" else "gradient")
    viewer._show_path.value = False
    run(1)
    viewer._requests.add("style")
    run(0.1)
    assert not viewer._frustum.visible
    viewer._update_map()
    run(2)
    assert all(handle.point_shape == POINT_SHAPES[-1] for handle in viewer._blocks.values())     # new ones too


def test_controls_are_connected(open_viewer):
    viewer, run = open_viewer(FakeOdin())
    for control in (viewer._mode, viewer._shape, viewer._size, viewer._flat, viewer._show_path, viewer._show_removed):
        assert control._impl.update_cb


def test_latest_frame(open_viewer):
    viewer, run = open_viewer(FakeOdin(turning=False))
    run(3)
    viewer._mode.value = "Latest frame"
    viewer._requests.add("style")
    before = len(viewer._map)
    run(5)
    assert viewer._latest is not None and len(viewer._latest.points) == viewer._cloud_points > 1000
    assert len(viewer._map) == before and not any(handle.visible for handle in viewer._blocks.values())
    viewer._mode.value = "Accumulate"
    viewer._requests.add("style")
    run(1)
    assert viewer._latest is None and all(handle.visible for handle in viewer._blocks.values())


def test_max_range_and_min_hits(open_viewer):
    fake = FakeOdin(turning=False)
    viewer, run = open_viewer(fake, max_range=3.0, min_hits=8)
    run(0.7)
    assert len(viewer._map) == 0                         # seven frames
    run(2)
    xyz, _ = viewer._map.points()
    assert len(xyz) > 1000 and np.linalg.norm(xyz, axis=1).max() < 3.05


def test_reset(open_viewer):
    viewer, run = open_viewer(FakeOdin(turning=False))
    run(3)
    old = len(viewer._map)
    viewer._requests.add("reset")
    viewer._odin.clouds = False
    run(0.3)
    assert old > 1000 and len(viewer._map) == 0 and not viewer._blocks and len(viewer._path) == 1


def test_full_map(open_viewer):
    viewer, run = open_viewer(FakeOdin(), max_points=2000, dynamic=False)
    run(3)
    size = len(viewer._map)
    assert size >= 2000 and "full (reset to continue)" in viewer._status.content
    run(3)
    assert len(viewer._map) == size


def test_save_ply(open_viewer, tmp_path):
    viewer, run = open_viewer(FakeOdin(turning=False))
    viewer._requests.add("ply")
    run(0.1)
    assert "empty" in viewer._saved.content
    run(2)
    viewer._requests.add("ply")
    run(0.1)
    saved = list((tmp_path / "maps").glob("odin_map_*.ply"))
    assert len(saved) == 1 and saved[0].name in viewer._saved.content
    assert saved[0].stat().st_size > 15 * 1000


def test_save_device_map(open_viewer, tmp_path):
    fake = FakeOdin(turning=False)
    viewer, run = open_viewer(fake)
    viewer._requests.add("device map")
    run(0.1)
    deadline = time.time() + 5
    while "Saved" not in viewer._saved.content and time.time() < deadline:
        time.sleep(0.02)
    assert fake.saved and fake.saved[0][0] == str(tmp_path / "maps") and fake.saved[0][1].endswith(".bin")
    assert "--relocalization-map" in viewer._saved.content


def test_record_imu(open_viewer, tmp_path):
    viewer, run = open_viewer(FakeOdin(turning=False))
    viewer._requests.add("imu")
    run(0.1)
    assert viewer._imu is not None and viewer._imu_button.label == "Stop recording the IMU"
    run(2)
    time.sleep(0.3)                                    # the recorder writes from its own thread
    viewer._update_status()
    assert "Recording the IMU" in viewer._status.content
    viewer._requests.add("imu")
    run(0.1)
    saved = list((tmp_path / "maps").glob("odin_imu_*.csv"))
    assert viewer._imu is None and len(saved) == 1 and saved[0].name in viewer._saved.content
    lines = saved[0].read_text().splitlines()
    assert lines[0].startswith("device_ts,host_time_s") and 700 < len(lines) - 1 <= 1000
    viewer._requests.add("imu")
    run(0.1)
    viewer.close()                                     # a recording still running is finished
    assert viewer._imu is None and len(list((tmp_path / "maps").glob("odin_imu_*.csv"))) >= 1


# -------------------------------------------------------------------- status

@pytest.mark.parametrize("options, text", [
    ({"clouds": False}, "the sensor is covered"),
    ({"poses": False}, "No pose"),
])
def test_missing_streams_are_explained(open_viewer, options, text):
    viewer, run = open_viewer(FakeOdin(turning=False, **options))
    run(4)
    assert text not in viewer._status.content            # not before it had time to start
    run(3)
    assert text in viewer._status.content


def test_disconnected_odin_is_explained(open_viewer):
    fake = FakeOdin(turning=False)
    viewer, run = open_viewer(fake)
    run(2)
    fake.is_connected = False
    run(2)
    assert "The Odin was disconnected." in viewer._status.content


def test_out_of_range_options_are_limited(open_viewer):
    viewer, _ = open_viewer(FakeOdin(), max_range=100.0, min_hits=0, trail_ttl=0.0, point_scale=9.0)
    assert (viewer._range.value, viewer._hits.value, viewer._ttl.value, viewer._size.value) == (15.0, 1, 0.5, 2.5)


# ------------------------------------------------------------------- command

def test_command_runs_until_ctrl_c():
    code = f"""
        import signal, sys, time
        signal.signal(signal.SIGINT, signal.default_int_handler)
        sys.path.insert(0, {os.path.dirname(__file__)!r})
        import odinlib.viewer, odinlib.cli
        from fake_odin import FakeOdin
        class Sensor(FakeOdin):
            begin = time.time()
            time = property(lambda self: time.time() - self.begin, lambda self, value: None)
            def start(self, **options): print("START", options, flush=True); return True
            def stop(self): print("STOPPED", flush=True)
        odinlib.viewer.OdinSensor = Sensor
        sys.exit(odinlib.cli.main(["view", "--host", "127.0.0.1", "--port", "{free_port()}", "--map-mode", "0",
                                   "--point-shape", "circle", "--no-dynamic"]))
    """
    process = subprocess.Popen([sys.executable, "-u", "-c", textwrap.dedent(code)], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
    output = ""
    while "Ctrl-C to stop" not in output:
        line = process.stdout.readline()
        assert line, output
        output += line
    time.sleep(2)
    process.send_signal(signal.SIGINT)
    rest, _ = process.communicate(timeout=30)
    assert "'map_mode': 0" in output
    assert process.returncode == 0 and "STOPPED" in rest and "Traceback" not in rest, rest


def test_command_without_viser(monkeypatch, capsys):
    from odinlib import cli
    monkeypatch.setitem(sys.modules, "odinlib.viewer", None)
    assert cli.main(["view"]) == 1
    assert "pip install viser" in capsys.readouterr().err


def test_command_reports_a_missing_odin(monkeypatch, capsys):
    from odinlib import cli

    class Sensor:
        problem = "The Odin did not connect in time."
        stopped = False

        def start(self, **options):
            return False

        def stop(self):
            Sensor.stopped = True

    monkeypatch.setattr(viewer_module, "OdinSensor", Sensor)
    assert cli.main(["view"]) == 1 and Sensor.stopped
    assert "did not connect in time" in capsys.readouterr().err
