"""Live view of an Odin in the browser, made with viser: `odinlib view`.

Shows what the Odin delivers in SLAM mode: its pose and path, the current cloud,
the map the clouds add up to, the camera image, and the rate of every stream. It
only reads the Odin, so it also serves as a check that everything works.

Needs viser and Pillow: pip install viser pillow
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
import viser
from PIL import Image

from ._convert import cloud_to_points, decode_image, pose_to_matrix
from ._sensor import OdinSensor

#: Camera axes (x right, y down, z forward) in the Odin's frame (x forward, y left, z up), as (w, x, y, z).
_CAMERA_IN_ODIN = (0.5, -0.5, 0.5, -0.5)

_STREAMS = (("Pose", "odom"), ("Pose at IMU rate", "odom_hf"), ("Cloud", "cloud"), ("Camera", "rgb"), ("IMU", "imu"))


class VoxelMap:
    """Keeps the first point seen in each cube of `voxel` metres."""

    def __init__(self, voxel: float, limit: int = 1_500_000):
        self.voxel = voxel
        self.limit = limit
        self._cells = np.empty(0, np.int64)         # sorted

    def __len__(self) -> int:
        return len(self._cells)

    def add(self, xyz: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Add points; returns those that were new."""
        index = np.floor(xyz / self.voxel).astype(np.int64) + (1 << 20)
        cells, first = np.unique((index[:, 0] << 42) | (index[:, 1] << 21) | index[:, 2], return_index=True)
        at = np.searchsorted(self._cells, cells)
        new = np.ones(len(cells), bool)
        inside = at < len(self._cells)
        new[inside] = self._cells[at[inside]] != cells[inside]
        new &= np.cumsum(new) <= self.limit - len(self._cells)
        self._cells = np.insert(self._cells, at[new], cells[new])
        return xyz[first[new]], rgb[first[new]]


class OdinViewer:
    """Shows an OdinSensor that streams in SLAM mode.

        with OdinSensor() as odin:
            OdinViewer(odin).run()
    """

    def __init__(self, odin: OdinSensor, port: int = 8080, host: str = "0.0.0.0", voxel: float = 0.03,
                 max_range: float = 8.0):
        self._odin = odin
        self._max_range = max_range
        self._clock = time.monotonic
        self._map = VoxelMap(voxel)
        self._cloud = None                          # viser handle of the current cloud
        self._chunks: list[tuple] = []              # (viser handle, points, colours) of the map
        self._chunk_number = 0
        self._pending: list[tuple[np.ndarray, np.ndarray]] = []
        self._path: list[np.ndarray] = []
        self._position = np.zeros(3)
        self._stamps: dict[str, int] = {}           # timestamp of the frame shown last, per kind
        self._due: dict[str, float] = {}
        self._clear = False
        self._live_points = 0
        version = odin.get_version() or {}
        self._firmware = ".".join(str(part) for part in version.get("soc", ())) or "unknown"
        self._started = self._rates_at = self._clock()
        self._counts = odin.counts()
        self._rates: dict[str, float] = {}

        self.server = viser.ViserServer(host=host, port=port, label="Odin", verbose=False)
        scene, gui = self.server.scene, self.server.gui
        scene.set_up_direction("+z")
        self.server.initial_camera.up = (0.0, 0.0, 1.0)
        self.server.initial_camera.position = (-4.0, 0.0, 3.0)
        self.server.initial_camera.look_at = (0.0, 0.0, 0.0)
        scene.add_frame("/start", axes_length=0.5, axes_radius=0.01)
        self._frame = scene.add_frame("/odin", axes_length=0.25, axes_radius=0.012)
        scene.add_camera_frustum("/odin/camera", fov=math.radians(83), aspect=1600 / 1296, scale=0.2,
                                 color=(240, 160, 20), wxyz=_CAMERA_IN_ODIN)

        self._image = gui.add_image(np.zeros((260, 320, 3), np.uint8), label="Camera", format="jpeg")
        self._status = gui.add_markdown("Waiting for the Odin")
        self._show_live = gui.add_checkbox("Current cloud", initial_value=True)
        self._show_map = gui.add_checkbox("Map", initial_value=True)
        self._build_map = gui.add_checkbox("Add to the map", initial_value=True)
        self._size = gui.add_slider("Point size (m)", min=0.002, max=0.05, step=0.001, initial_value=min(0.02, voxel))
        gui.add_button("Clear the map and path").on_click(lambda _: setattr(self, "_clear", True))
        gui.add_button("Look at the Odin").on_click(lambda event: self._look(event.client))

        self._show_live.on_update(lambda _: self._apply_settings())
        self._show_map.on_update(lambda _: self._apply_settings())
        self._size.on_update(lambda _: self._apply_settings())

    @property
    def port(self) -> int:
        return self.server.get_port()

    def _apply_settings(self) -> None:
        if self._cloud is not None:
            self._cloud.visible = self._show_live.value
            self._cloud.point_size = self._size.value * 1.5
        for handle, _points, _colours in self._chunks:
            handle.visible = self._show_map.value
            handle.point_size = self._size.value

    def run(self) -> None:
        """Keep the view up to date until Ctrl-C."""
        while True:
            self.update()
            time.sleep(0.04)

    def update(self) -> None:
        """Show what has arrived since the last call."""
        if self._clear:
            self._clear = False
            self._clear_map()
        self._update_pose()
        if self._is_due("image", 0.2):
            self._update_image()
        if self._is_due("cloud", 0.2):
            self._update_cloud()
        if self._is_due("map", 0.5):
            self._update_map()
        if self._is_due("path", 0.5):
            self._update_path()
        if self._is_due("status", 1.0):
            self._update_status()

    # ------------------------------------------------------------------ parts

    def _is_due(self, what: str, every: float) -> bool:
        now = self._clock()
        if now < self._due.get(what, 0.0):
            return False
        self._due[what] = now + every
        return True

    def _is_new(self, kind: str, frame: dict | None) -> bool:
        if frame is None or frame["timestamp"] == self._stamps.get(kind):
            return False
        self._stamps[kind] = frame["timestamp"]
        return True

    def _update_pose(self) -> None:
        pose = self._odin.get_odom_hf() or self._odin.get_odom()
        if pose is None:
            return
        x, y, z, w = (float(value) for value in pose["quat_xyzw"])
        self._position = np.asarray(pose["pos"], float)
        self._frame.wxyz = (w, x, y, z)
        self._frame.position = tuple(self._position)
        if not self._path or np.linalg.norm(self._position - self._path[-1]) > 0.03:
            self._path.append(self._position)

    def _update_image(self) -> None:
        frame = self._odin.get_rgb()
        if self._is_new("rgb", frame):
            try:
                self._image.image = thumbnail(frame, 640)
            except (OSError, ValueError):
                pass                                # a damaged frame, the next one follows

    def _update_cloud(self) -> None:
        cloud = self._odin.get_cloud()
        if not self._is_new("cloud", cloud):
            return
        xyz, rgb = cloud_to_points(cloud)
        near = np.linalg.norm(xyz - self._position, axis=1) < self._max_range
        xyz, rgb = xyz[near], rgb[near]
        self._live_points = len(xyz)
        if len(xyz) and self._show_live.value:
            step = max(1, len(xyz) // 30_000)
            self._cloud = self.server.scene.add_point_cloud(
                "/cloud", xyz[::step], rgb[::step], point_size=self._size.value * 1.5, precision="float32")
        if len(xyz) and self._build_map.value:
            points, colours = self._map.add(xyz, rgb)
            if len(points):
                self._pending.append((points, colours))

    def _update_map(self) -> None:
        if self._pending:
            points, colours = (np.concatenate(parts) for parts in zip(*self._pending))
            self._pending.clear()
            self._add_chunk(points, colours)
        # Many small clouds slow the browser down: put the newest ones together.
        small = [chunk for chunk in self._chunks if len(chunk[1]) < 50_000]
        if len(small) > 20:
            points, colours = (np.concatenate(parts) for parts in zip(*(chunk[1:] for chunk in small)))
            self._chunks = [chunk for chunk in self._chunks if len(chunk[1]) >= 50_000]
            self._add_chunk(points, colours)
            for handle, _points, _colours in small:
                handle.remove()

    def _add_chunk(self, points: np.ndarray, colours: np.ndarray) -> None:
        self._chunk_number += 1
        handle = self.server.scene.add_point_cloud(
            f"/map/{self._chunk_number}", points, colours, point_size=self._size.value, precision="float32",
            visible=self._show_map.value)
        self._chunks.append((handle, points, colours))

    def _clear_map(self) -> None:
        for handle, _points, _colours in self._chunks:
            handle.remove()
        self._chunks.clear()
        self._pending.clear()
        self._map = VoxelMap(self._map.voxel, self._map.limit)
        self._path = [self._position]

    def _update_path(self) -> None:
        if len(self._path) > 4000:
            self._path = self._path[::2]
        if len(self._path) > 1:
            points = np.asarray(self._path, np.float32)
            self.server.scene.add_line_segments(
                "/path", np.stack([points[:-1], points[1:]], axis=1), colors=(40, 140, 255))

    def _look(self, client) -> None:
        if client is not None:
            client.camera.position = tuple(self._position + (-2.0, 0.0, 1.5))
            client.camera.look_at = tuple(self._position)

    def _update_status(self) -> None:
        now, counts = self._clock(), self._odin.counts()
        seconds = now - self._rates_at
        if seconds > 0.5:
            self._rates = {key: (counts[key] - self._counts.get(key, 0)) / seconds for _name, key in _STREAMS}
            self._rates_at, self._counts = now, counts
        lines = [f"**Odin** with firmware {self._firmware}, SDK {self._odin.sdk}"]
        problem = self._problem(counts, now)
        if problem:
            lines.append(f"**{problem}**")
        lines.append("| Stream | per second | total |\n|:--|--:|--:|\n" + "\n".join(
            f"| {name} | {self._rates.get(key, 0.0):.1f} | {counts[key]} |" for name, key in _STREAMS))
        pose = self._odin.get_odom()
        if pose:
            matrix = pose_to_matrix(pose)
            roll = math.degrees(math.atan2(matrix[2, 1], matrix[2, 2]))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, -matrix[2, 0]))))
            yaw = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
            x, y, z = matrix[:3, 3]
            lines.append(f"Position `{x:+.2f} {y:+.2f} {z:+.2f}` m  \n"
                         f"Roll, pitch, yaw `{roll:+.0f} {pitch:+.0f} {yaw:+.0f}`°")
        full = " (full: clear it)" if len(self._map) >= self._map.limit else ""
        lines.append(f"Cloud {self._live_points:,} points, map {len(self._map):,} points{full}")
        self._status.content = "\n\n".join(lines)

    def _problem(self, counts: dict, now: float) -> str:
        if not self._odin.connected():
            return self._odin.problem
        if now - self._started < 5:
            return ""
        if not self._rates.get("odom"):
            return "No pose: SLAM is not running. If the Odin was in raw mode before, power-cycle it."
        if not self._rates.get("cloud"):
            return "The pose arrives, but no cloud: the sensor is covered or sees nothing in range."
        return ""


def thumbnail(frame: dict, width: int) -> np.ndarray:
    """RGB image of a `get_rgb()` frame, at most `width` pixels wide."""
    if frame["is_jpeg"]:
        image = Image.open(io.BytesIO(np.asarray(frame["data"], np.uint8).tobytes()))
        image.draft("RGB", (width, width))          # decode at a fraction of the size, much faster
        image = image.convert("RGB")
        image.thumbnail((width, width))
        return np.asarray(image)
    step = max(1, -(-int(frame["width"]) // width))
    return decode_image(frame)[::step, ::step]


def view(port: int = 8080, host: str = "0.0.0.0", voxel: float = 0.03, max_range: float = 8.0) -> None:
    """Connect to the Odin and show it until Ctrl-C."""
    print("Connecting to the Odin...")
    with OdinSensor() as odin:
        viewer = OdinViewer(odin, port=port, host=host, voxel=voxel, max_range=max_range)
        print(f"\nOpen http://localhost:{viewer.port} in a browser"
              + (f", or http://<address of this computer>:{viewer.port} on another one" if host == "0.0.0.0" else "")
              + ". Ctrl-C to stop.", flush=True)
        try:
            viewer.run()
        except KeyboardInterrupt:
            print("\nStopping the Odin...")
