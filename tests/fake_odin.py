"""A stand-in for OdinSensor that looks around in a made-up room (for test_viewer.py)."""

import io
import math

import numpy as np


class FakeOdin:
    sdk = "0.12.0"
    problem = "The Odin was disconnected."

    def __init__(self, jpeg: bool = True, clouds: bool = True, poses: bool = True):
        self.time = 0.0
        self.is_connected = True
        self.jpeg, self.clouds, self.poses = jpeg, clouds, poses
        rng = np.random.default_rng(1)
        self.room = np.concatenate([self._room(rng), self._box(rng, (2.2, 1.2, -0.9), (0.8, 0.6, 1.2), (200, 60, 50)),
                                    self._box(rng, (-1.5, -1.8, -1.1), (1.0, 0.7, 0.8), (60, 120, 210)),
                                    self._box(rng, (2.5, -2.0, -0.6), (0.5, 0.5, 1.8), (70, 170, 90))])

    @staticmethod
    def _room(rng, size=(8.0, 6.0, 2.7), floor=-1.5, n=160_000):
        x, y, z = size
        area = np.array([x * y, x * z, x * z, y * z, y * z])
        side = rng.choice(5, n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        points = np.empty((n, 3))
        colours = np.empty((n, 3))
        for index in range(5):
            at = side == index
            if index == 0:
                points[at] = np.c_[(u[at] - 0.5) * x, (v[at] - 0.5) * y, np.full(at.sum(), floor)]
                tiles = (np.floor(points[at, 0]) + np.floor(points[at, 1])) % 2
                colours[at] = np.where(tiles[:, None] > 0, (150, 130, 105), (120, 100, 80))
            elif index < 3:
                points[at] = np.c_[(u[at] - 0.5) * x, np.full(at.sum(), (1.5 - index) * y), floor + v[at] * z]
                colours[at] = (205, 200, 190)
            else:
                points[at] = np.c_[np.full(at.sum(), (3.5 - index) * x), (u[at] - 0.5) * y, floor + v[at] * z]
                colours[at] = (180, 195, 205)
        return np.c_[points + rng.normal(0, 0.004, points.shape), colours]

    @staticmethod
    def _box(rng, centre, size, colour, n=9000):
        points = (rng.random((n, 3)) - 0.5) * size
        axis = rng.integers(0, 3, n)
        points[np.arange(n), axis] = np.sign(rng.random(n) - 0.5) * np.asarray(size)[axis] / 2
        return np.c_[points + centre, np.tile(np.asarray(colour) * (0.8 + 0.2 * rng.random()), (n, 1))]

    # -------------------------------------------------------- like OdinSensor

    def yaw(self):
        return 0.5 * self.time

    def position(self):
        return np.array([1.0 * math.cos(0.3 * self.time) - 1.0, 1.0 * math.sin(0.3 * self.time), 0.05 * math.sin(self.time)])

    def _count(self, per_second):
        return int(self.time * per_second)

    def connected(self):
        return self.is_connected

    def counts(self):
        return {"rgb": self._count(10), "cloud": self._count(10) * self.clouds, "odom": self._count(10) * self.poses,
                "odom_hf": self._count(400) * self.poses, "imu": self._count(400), "depth": 0}

    def get_version(self):
        return {"soc": (0, 12, 0)}

    def get_odom(self):
        if not self.poses or self.time == 0:
            return None
        half = self.yaw() / 2
        return {"timestamp_ns": int(self.time * 1e9), "pos": self.position(),
                "quat_xyzw": [0.0, 0.0, math.sin(half), math.cos(half)]}

    get_odom_hf = get_odom

    def get_cloud(self):
        if not self.clouds or self.time == 0:
            return None
        offset = self.room[:, :3] - self.position()
        angle = np.arctan2(offset[:, 1], offset[:, 0]) - self.yaw()
        seen = np.abs(np.angle(np.exp(1j * angle))) < math.radians(60)
        chosen = np.flatnonzero(seen)
        chosen = np.random.default_rng(self._count(10)).choice(chosen, min(20_000, len(chosen)), replace=False)
        raw = np.zeros((len(chosen), 7), np.int32)
        raw[:, :3] = np.rint(self.room[chosen, :3] * 1e4)
        raw[:, 3:6] = self.room[chosen, 3:]
        return {"timestamp": self._count(10), "n": len(raw), "xyzrgba": raw}

    def get_rgb(self):
        if self.time == 0:
            return None
        width, height = 1600, 1296
        if not self.jpeg:
            return {"timestamp": self._count(10), "width": width, "height": height, "is_jpeg": False,
                    "data": np.full(width * height * 3 // 2, 128, np.uint8)}
        from PIL import Image

        column = (np.arange(width) / width * 255 + 80 * self.yaw()) % 255
        image = np.zeros((height, width, 3), np.uint8)
        image[..., 0], image[..., 1], image[..., 2] = column, np.arange(height)[:, None] / height * 255, 90
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "JPEG")
        return {"timestamp": self._count(10), "width": width, "height": height, "is_jpeg": True,
                "data": np.frombuffer(buffer.getvalue(), np.uint8)}
