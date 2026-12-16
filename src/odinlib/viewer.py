"""Live view of an Odin in the browser, made with viser: `odinlib view`.

Builds a coloured voxel map from the SLAM clouds and removes what has moved from
it, and shows the pose, the path, the camera image and the rate of every stream.

Needs viser and Pillow: pip install viser pillow
"""

from __future__ import annotations

import io
import math
import os
import threading
import time
from collections import deque

import numpy as np
import viser
from PIL import Image

from ._convert import cloud_to_points, decode_image, pose_to_matrix
from ._sensor import OdinConnectionError, OdinSensor
from .imu import ImuRecorder
from .voxel_map import VoxelMap

POINT_SHAPES = ("square", "circle", "rounded", "diamond", "sparkle")

#: Camera axes (x right, y down, z forward) in the Odin's frame (x forward, y left, z up), as (w, x, y, z).
_CAMERA_IN_ODIN = (0.5, -0.5, 0.5, -0.5)

_STREAMS = (("Pose", "odom"), ("Pose at IMU rate", "odom_hf"), ("Cloud", "cloud"), ("Camera", "rgb"), ("IMU", "imu"))


class OdinViewer:
    """Shows an OdinSensor that streams in SLAM mode.

        with OdinSensor() as odin:
            OdinViewer(odin).run()

    The options are the initial values of the controls in the browser.
    """

    def __init__(
        self,
        odin: OdinSensor,
        port: int = 8080,
        host: str = "0.0.0.0",
        voxel: float = 0.04,
        max_range: float = 5.0,
        min_hits: int = 2,
        dynamic: bool = True,
        trail_ttl: float = 2.0,
        promote_age: int = 15,
        carve_range: float = 4.5,
        max_points: int = 1_500_000,
        point_shape: str = "square",
        point_scale: float = 1.2,
        save_dir: str = "maps",
    ):
        self._odin = odin
        self._voxel = voxel
        self._carve_range = carve_range
        self._promote_age = promote_age
        self._max_points = max_points
        self._save_dir = save_dir
        self._clock = time.monotonic
        self._due: dict[str, float] = {}
        self._stamps: dict[str, int] = {}                       # timestamp of the frame shown last, per stream
        self._requests: set[str] = set()                        # buttons pressed, handled in update()
        self._poses: deque[tuple[float, np.ndarray]] = deque(maxlen=200)
        self._pose: np.ndarray | None = None
        self._path: list[np.ndarray] = []
        self._cloud_points = 0
        self._removed: deque[tuple[float, np.ndarray]] = deque()
        self._blocks: dict[int, object] = {}                    # viser handle of each block of the map
        self._latest = self._flash = self._path_handle = None
        self._imu: ImuRecorder | None = None
        self._map = VoxelMap(voxel, carve_range)
        version = odin.get_version() or {}
        self._firmware = ".".join(str(part) for part in version.get("soc", ())) or "unknown"
        self._started = self._rates_at = self._clock()
        self._counts = odin.counts()
        self._rates: dict[str, float] = {}

        self.server = viser.ViserServer(host=host, port=port, label="Odin", verbose=False)
        scene, gui = self.server.scene, self.server.gui
        scene.set_up_direction("+z")
        self.server.initial_camera.up = (0.0, 0.0, 1.0)
        self.server.initial_camera.position = (-3.0, 0.0, 1.5)
        self.server.initial_camera.look_at = (1.0, 0.0, 0.0)
        scene.add_frame("/world", axes_length=0.5, axes_radius=0.01)
        self._frame = scene.add_frame("/odin", axes_length=0.25, axes_radius=0.012)
        self._frustum = scene.add_camera_frustum("/odin/camera", fov=math.radians(83), aspect=1600 / 1296, scale=0.2,
                                                 color=(240, 160, 20), wxyz=_CAMERA_IN_ODIN)

        self._image = gui.add_image(np.zeros((260, 320, 3), np.uint8), label="Odin RGB", format="jpeg")
        self._mode = gui.add_dropdown("Cloud display", ("Accumulate", "Latest frame"), initial_value="Accumulate")
        self._range = gui.add_slider("Max range (m)", min=1.0, max=15.0, step=0.5,
                                     initial_value=float(np.clip(max_range, 1.0, 15.0)))
        self._hits = gui.add_slider("Min hits (denoise)", min=1, max=8, step=1,
                                    initial_value=int(np.clip(min_hits, 1, 8)))
        self._dynamic = gui.add_checkbox("Dynamic removal", initial_value=bool(dynamic))
        self._ttl = gui.add_slider("Trail decay TTL (s)", min=0.5, max=8.0, step=0.5,
                                   initial_value=float(np.clip(trail_ttl, 0.5, 8.0)))
        self._show_removed = gui.add_checkbox("Show dynamic clearing", initial_value=False)
        with gui.add_folder("Appearance"):
            self._shape = gui.add_dropdown("Point shape", POINT_SHAPES, initial_value=point_shape)
            self._size = gui.add_slider("Point size (×voxel)", min=0.4, max=2.5, step=0.1,
                                        initial_value=float(np.clip(point_scale, 0.4, 2.5)))
            self._flat = gui.add_checkbox("Flat shading", initial_value=False)
            self._show_path = gui.add_checkbox("Show path and camera", initial_value=True)
        self._status = gui.add_markdown("Waiting for the Odin")
        reset = gui.add_button("Reset map")
        look = gui.add_button("Look at the Odin")
        with gui.add_folder("Save"):
            save_ply = gui.add_button("Save map (PLY)")
            save_device = gui.add_button("Save device map (.bin)")
            self._imu_button = gui.add_button("Record IMU (CSV)")
            self._saved = gui.add_markdown("No map saved yet")

        # These run in viser's threads: they only leave a note for update().
        for control in (self._mode, self._shape, self._size, self._flat, self._show_path, self._show_removed):
            control.on_update(lambda _: self._requests.add("style"))
        reset.on_click(lambda _: self._requests.add("reset"))
        save_ply.on_click(lambda _: self._requests.add("ply"))
        save_device.on_click(lambda _: self._requests.add("device map"))
        self._imu_button.on_click(lambda _: self._requests.add("imu"))
        look.on_click(lambda event: self._look(event.client))

    @property
    def port(self) -> int:
        return self.server.get_port()

    def run(self) -> None:
        """Keep the view up to date until Ctrl-C."""
        while True:
            begin = time.monotonic()
            self.update()
            time.sleep(max(0.002, 0.03 - (time.monotonic() - begin)))

    def update(self) -> None:
        """Show what has arrived since the last call."""
        for request, handle in (("reset", self._reset), ("style", self._apply_style), ("ply", self._save_ply),
                                ("device map", self._save_device_map), ("imu", self._toggle_imu)):
            if request in self._requests:
                self._requests.discard(request)
                handle()
        self._update_pose()
        self._update_image()
        self._update_cloud()
        if self._dynamic.value and self._mode.value == "Accumulate" and self._is_due("decay", 0.5):
            self._map.decay(self._clock(), self._promote_age, self._ttl.value)
        if self._is_due("map", 0.5):
            self._update_map()
        if self._is_due("removed", 0.2):
            self._update_removed()
        if self._is_due("path", 0.5):
            self._update_path()
        if self._is_due("status", 1.0):
            self._update_status()

    # ------------------------------------------------------------------ frames

    def _is_due(self, what: str, every: float) -> bool:
        now = self._clock()
        if now < self._due.get(what, 0.0):
            return False
        self._due[what] = now + every
        return True

    def _is_new(self, stream: str, frame: dict | None) -> bool:
        if frame is None or frame["timestamp"] == self._stamps.get(stream):
            return False
        self._stamps[stream] = frame["timestamp"]
        return True

    def _update_pose(self) -> None:
        odom = self._odin.get_odom_hf() or self._odin.get_odom()
        if odom is None:
            return
        self._pose = pose_to_matrix(odom)
        stamp = seconds(odom["timestamp_ns"])
        if not self._poses or self._poses[-1][0] != stamp:
            self._poses.append((stamp, self._pose))
        x, y, z, w = (float(value) for value in odom["quat_xyzw"])
        self._frame.wxyz = (w, x, y, z)
        self._frame.position = tuple(self._pose[:3, 3])
        if not self._path or np.linalg.norm(self._pose[:3, 3] - self._path[-1]) > 0.03:
            self._path.append(self._pose[:3, 3])

    def _update_image(self) -> None:
        frame = self._odin.get_rgb()
        if self._is_new("rgb", frame):
            try:
                self._image.image = thumbnail(frame, 640)
            except (OSError, ValueError):
                pass                                            # a damaged frame, the next one follows

    def _pose_at(self, stamp: float) -> np.ndarray | None:
        """The pose when a cloud was taken, as far as it is known."""
        if self._poses:
            nearest = min(self._poses, key=lambda pose: abs(pose[0] - stamp))
            if abs(nearest[0] - stamp) < 0.5:                   # the same clock
                return nearest[1]
        return self._pose

    def _update_cloud(self) -> None:
        cloud = self._odin.get_cloud()
        if not self._is_new("cloud", cloud):
            return
        xyz, rgb = cloud_to_points(cloud)
        pose = self._pose_at(seconds(cloud["timestamp"]))
        near = np.ones(len(xyz), bool)
        if pose is not None:
            near = np.linalg.norm(xyz - pose[:3, 3].astype(np.float32), axis=1) <= self._range.value
        self._cloud_points = int(near.sum())
        if not len(xyz):
            return
        if self._mode.value == "Latest frame":
            if self._cloud_points:
                self._latest = self.server.scene.add_point_cloud("/latest", xyz[near], rgb[near], **self._style())
            return
        if len(self._map) < self._max_points:
            self._map.update(xyz[near], rgb[near], int(self._hits.value), self._clock())
        if self._dynamic.value and pose is not None:
            # With the far points too: they prove that nothing is in between.
            if self._map.carve(xyz, pose):
                self._removed.append((self._clock(), self._map.last_carved))

    # -------------------------------------------------------------------- scene

    def _style(self) -> dict:
        return {"point_size": self._voxel * self._size.value, "point_shape": self._shape.value,
                "point_shading": "flat" if self._flat.value else "gradient", "precision": "float32"}

    def _apply_style(self) -> None:
        style = self._style()
        accumulate = self._mode.value == "Accumulate"
        for handle in list(self._blocks.values()) + [self._latest] * (self._latest is not None):
            handle.point_size = style["point_size"]
            handle.point_shape = style["point_shape"]
            handle.point_shading = style["point_shading"]
        for handle in self._blocks.values():
            handle.visible = accumulate
        if self._latest is not None and accumulate:
            self._latest.remove()
            self._latest = None
        self._frustum.visible = self._show_path.value
        if self._path_handle is not None:
            self._path_handle.visible = self._show_path.value

    def _update_map(self) -> None:
        """Send the blocks of the map that changed, at most some 200,000 points per second."""
        sent = 0
        for block, (xyz, rgb) in self._map.changed_blocks().items():
            if len(xyz):
                self._blocks[block] = self.server.scene.add_point_cloud(
                    f"/map/{block}", xyz, rgb, visible=self._mode.value == "Accumulate", **self._style())
                sent += len(xyz)
            elif block in self._blocks:
                self._blocks.pop(block).remove()
        self._due["map"] = self._clock() + max(0.5, sent / 200_000)

    def _update_removed(self) -> None:
        """Flash in red what was carved out of the map in the last second."""
        while self._removed and self._clock() - self._removed[0][0] > 1.0:
            self._removed.popleft()
        if self._show_removed.value and self._removed:
            points = np.concatenate([points for _time, points in self._removed])
            self._flash = self.server.scene.add_point_cloud(
                "/removed", points, (255, 40, 40), point_size=self._voxel * self._size.value * 1.5,
                point_shape="square", precision="float32")
        elif self._flash is not None:
            self._flash.remove()
            self._flash = None

    def _update_path(self) -> None:
        if len(self._path) > 4000:
            self._path = self._path[::2]
        if len(self._path) > 1:
            points = np.asarray(self._path, np.float32)
            self._path_handle = self.server.scene.add_line_segments(
                "/path", np.stack([points[:-1], points[1:]], axis=1), colors=(40, 140, 255),
                visible=self._show_path.value)

    def _look(self, client) -> None:
        if client is not None and self._pose is not None:
            client.camera.position = tuple(self._pose[:3, 3] + (-2.0, 0.0, 1.5))
            client.camera.look_at = tuple(self._pose[:3, 3])

    # ------------------------------------------------------------------ buttons

    def _reset(self) -> None:
        for handle in self._blocks.values():
            handle.remove()
        self._blocks.clear()
        self._removed.clear()
        self._map = VoxelMap(self._voxel, self._carve_range)
        self._path = self._path[-1:]
        if self._path_handle is not None:
            self._path_handle.remove()
            self._path_handle = None

    def _save_ply(self) -> None:
        xyz, rgb = self._map.points()
        if not len(xyz):
            self._saved.content = "The map is empty"
            return
        os.makedirs(self._save_dir, exist_ok=True)
        path = os.path.join(self._save_dir, time.strftime("odin_map_%Y%m%d_%H%M%S.ply"))
        write_ply(path, xyz, rgb)
        self._saved.content = f"Saved **{path}** ({len(xyz):,} points)"

    def _save_device_map(self) -> None:
        os.makedirs(self._save_dir, exist_ok=True)
        directory, name = os.path.abspath(self._save_dir), time.strftime("odin_reloc_%Y%m%d_%H%M%S.bin")
        self._saved.content = "Getting the map from the Odin, this can take two minutes"

        def save() -> None:
            code = self._odin.save_map(directory, name)
            self._saved.content = (
                f"Saved **{os.path.join(self._save_dir, name)}**. To localize in it: "
                f"`odinlib view --relocalization-map {os.path.join(self._save_dir, name)}`"
                if code == 0 else f"The Odin did not save its map (code {code})")

        threading.Thread(target=save, daemon=True).start()

    def _toggle_imu(self) -> None:
        """Start or stop recording every IMU sample to a CSV file."""
        if self._imu is None:
            os.makedirs(self._save_dir, exist_ok=True)
            path = os.path.join(self._save_dir, time.strftime("odin_imu_%Y%m%d_%H%M%S.csv"))
            self._imu = ImuRecorder(self._odin, path).start()
            self._imu_button.label = "Stop recording the IMU"
            self._saved.content = f"Recording the IMU to **{path}**"
        else:
            recorder, self._imu = self._imu, None
            recorder.stop()
            self._imu_button.label = "Record IMU (CSV)"
            self._saved.content = (f"Saved **{recorder.path}** ({recorder.written:,} IMU samples, "
                                   f"{recorder.missing} missing)")

    def close(self) -> None:
        """Finish an IMU recording that is still running."""
        if self._imu is not None:
            self._toggle_imu()

    # ------------------------------------------------------------------- status

    def _update_status(self) -> None:
        now, counts = self._clock(), self._odin.counts()
        elapsed = now - self._rates_at
        if elapsed > 0.5:
            self._rates = {key: (counts[key] - self._counts.get(key, 0)) / elapsed for _name, key in _STREAMS}
            self._rates_at, self._counts = now, counts
        lines = [f"**Odin** with firmware {self._firmware}, SDK {self._odin.sdk}"]
        problem = self._problem(now)
        if problem:
            lines.append(f"**{problem}**")
        full = ", full (reset to continue)" if len(self._map) >= self._max_points else ""
        if self._imu is not None:
            lines.append(f"Recording the IMU: {self._imu.written:,} samples, {self._imu.rate:.0f} per second, "
                         f"{self._imu.missing} missing")
        lines.append(f"Map {len(self._map):,} voxels{full}  \nCarved {self._map.carved_total:,}, "
                     f"decayed {self._map.decayed_total:,}  \nCloud {self._cloud_points:,} points")
        if self._pose is not None:
            rotation = self._pose[:3, :3]
            roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
            pitch = math.degrees(math.asin(max(-1.0, min(1.0, -rotation[2, 0]))))
            yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
            x, y, z = self._pose[:3, 3]
            lines.append(f"Position `{x:+.2f} {y:+.2f} {z:+.2f}` m  \n"
                         f"Roll, pitch, yaw `{roll:+.0f} {pitch:+.0f} {yaw:+.0f}`°")
        lines.append("| Stream | per second | total |\n|:--|--:|--:|\n" + "\n".join(
            f"| {name} | {self._rates.get(key, 0.0):.1f} | {counts[key]} |" for name, key in _STREAMS))
        self._status.content = "\n\n".join(lines)

    def _problem(self, now: float) -> str:
        if not self._odin.connected():
            return self._odin.problem
        if now - self._started < 5:
            return ""
        if not self._rates.get("odom"):
            return "No pose: SLAM is not running. If the Odin was in raw mode before, power-cycle it."
        if not self._rates.get("cloud"):
            return "The pose arrives, but no cloud: the sensor is covered or sees nothing in range."
        return ""


def seconds(timestamp: int) -> float:
    """The device's timestamps are in ns, us or ms, depending on the stream."""
    for limit, unit in ((1e14, 1e9), (1e11, 1e6), (1e8, 1e3)):
        if timestamp > limit:
            return timestamp / unit
    return float(timestamp)


def thumbnail(frame: dict, width: int) -> np.ndarray:
    """RGB image of a `get_rgb()` frame, at most `width` pixels wide."""
    if frame["is_jpeg"]:
        image = Image.open(io.BytesIO(np.asarray(frame["data"], np.uint8).tobytes()))
        image.draft("RGB", (width, width))                      # decodes at a fraction of the size, much faster
        image = image.convert("RGB")
        image.thumbnail((width, width))
        return np.asarray(image)
    step = max(1, -(-int(frame["width"]) // width))
    return decode_image(frame)[::step, ::step]


def write_ply(path: str, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write a coloured point cloud that MeshLab, CloudCompare or Open3D can open."""
    vertices = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                         ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for column, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        vertices[name] = rgb[:, column]
    with open(path, "wb") as file:
        file.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
                   "property float x\nproperty float y\nproperty float z\n"
                   "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n".encode("ascii"))
        vertices.tofile(file)


def view(port: int = 8080, host: str = "0.0.0.0", map_mode: int = 1, relocalization_map: str | None = None,
         **options) -> None:
    """Connect to the Odin and show it until Ctrl-C. `options` are those of OdinViewer."""
    print("Connecting to the Odin...")
    odin = OdinSensor()
    try:
        if not odin.start(map_mode=map_mode, relocalization_map=relocalization_map):
            raise OdinConnectionError(odin.problem)
        viewer = OdinViewer(odin, port=port, host=host, **options)
        print(f"\nOpen http://localhost:{viewer.port} in a browser"
              + (f", or http://<address of this computer>:{viewer.port} on another one" if host == "0.0.0.0" else "")
              + ". Ctrl-C to stop.", flush=True)
        try:
            viewer.run()
        finally:
            viewer.close()
    except KeyboardInterrupt:
        print("\nStopping the Odin...")
    finally:
        odin.stop()
