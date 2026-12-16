"""A stand-in for OdinSensor that looks around in a made-up room in which a person walks
(for test_viewer.py)."""

import io
import math

import numpy as np

EPOCH = 1_700_000_000_000_000_000           # ns, so that the timestamps look like the device's
PERSON = (150, 60, 200)


# The room, and the boxes in it: (low corner, high corner, colour).
ROOM = np.array([-4.0, -3.0, -1.5]), np.array([4.0, 3.0, 1.2])
BOXES = [
    ((1.8, 0.9, -1.5), (2.6, 1.5, -0.3), (200, 60, 50)),
    ((-2.0, -2.15, -1.5), (-1.0, -1.45, -0.7), (60, 120, 210)),
    ((3.0, -2.5, -1.5), (3.5, -2.0, 0.3), (70, 170, 90)),
]
BODY_RADIUS, BODY_TOP = 0.22, 0.2


def directions():
    """One direction per pixel of a 256 x 192, 120 x 90 degree sensor (x forward, y left, z up)."""
    azimuth, elevation = np.meshgrid(np.radians((np.arange(256) + 0.5) / 256 * 120 - 60),
                                     np.radians((np.arange(192) + 0.5) / 192 * 90 - 45))
    return np.stack([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth),
                     np.sin(elevation)], axis=-1).reshape(-1, 3)


def cast(origin, rays, person):
    """(distance, colour) of what each ray hits first."""
    with np.errstate(divide="ignore", invalid="ignore"):
        to_walls = np.where(rays > 0, ROOM[1] - origin, ROOM[0] - origin) / rays
        axis = np.argmin(to_walls, axis=1)
        distance = to_walls[np.arange(len(rays)), axis]
        at = origin + distance[:, None] * rays
        colour = np.array([(180, 195, 205), (205, 200, 190), (235, 235, 235)], float)[axis]
        floor = (axis == 2) & (rays[:, 2] < 0)
        dark = (np.floor(at[:, 0]) + np.floor(at[:, 1])) % 2 > 0
        colour[floor] = np.where(dark[floor, None], (120, 100, 80), (150, 130, 105))
        for low, high, paint in BOXES:
            near, far = (np.asarray(low) - origin) / rays, (np.asarray(high) - origin) / rays
            enter, leave = np.minimum(near, far).max(axis=1), np.maximum(near, far).min(axis=1)
            hit = (enter > 0) & (enter < leave) & (enter < distance)
            distance[hit], colour[hit] = enter[hit], paint
        if person is not None:
            offset, flat = origin[:2] - person[:2], rays[:, :2]
            a, b = (flat ** 2).sum(axis=1), (flat * offset).sum(axis=1)
            root = b ** 2 - a * ((offset ** 2).sum() - BODY_RADIUS ** 2)
            enter = (-b - np.sqrt(root)) / a
            hit = (root > 0) & (enter > 0) & (enter < distance) & (origin[2] + enter * rays[:, 2] < BODY_TOP)
            distance[hit], colour[hit] = enter[hit], PERSON
    return distance, colour


class FakeOdin:
    sdk = "0.12.0"
    problem = "The Odin was disconnected."

    def __init__(self, jpeg=True, clouds=True, poses=True, person=False, turning=True):
        self.time = 0.0
        self.is_connected = True
        self.saved = []
        self.jpeg, self.clouds, self.poses, self.person, self.turning = jpeg, clouds, poses, person, turning
        self.rays = directions()

    def person_at(self):
        """Walks through the view of the sensor and leaves after 5 s."""
        return np.array([2.2, -1.5 + 0.4 * self.time]) if self.person and self.time < 5 else None

    # -------------------------------------------------------- like OdinSensor

    def yaw(self):
        return 0.5 * self.time if self.turning else 0.0

    def position(self):
        if not self.turning:
            return np.zeros(3)
        return np.array([math.cos(0.3 * self.time) - 1.0, math.sin(0.3 * self.time), 0.05 * math.sin(self.time)])

    def _count(self, per_second):
        return int(round(self.time * per_second, 6))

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
        return {"timestamp_ns": EPOCH + int(self.time * 1e9), "pos": self.position(),
                "quat_xyzw": [0.0, 0.0, math.sin(half), math.cos(half)]}

    get_odom_hf = get_odom

    def get_cloud(self):
        if not self.clouds or self.time == 0:
            return None
        yaw, origin = self.yaw(), self.position()
        turn = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        rays = self.rays @ turn.T
        distance, colour = cast(origin, rays, self.person_at())
        distance = distance + np.random.default_rng(self._count(10)).normal(0, 0.004, len(distance))
        raw = np.zeros((len(rays), 7), np.int32)
        raw[:, :3] = np.rint((origin + distance[:, None] * rays) * 1e4)
        raw[:, 3:6] = colour
        return {"timestamp": EPOCH + self._count(10) * 100_000_000, "n": len(raw), "xyzrgba": raw}

    def get_rgb(self):
        if self.time == 0:
            return None
        width, height = 1600, 1296
        stamp = EPOCH + self._count(10) * 100_000_000
        if not self.jpeg:
            return {"timestamp": stamp, "width": width, "height": height, "is_jpeg": False,
                    "data": np.full(width * height * 3 // 2, 128, np.uint8)}
        from PIL import Image

        column = (np.arange(width) / width * 255 + 80 * self.yaw()) % 255
        image = np.zeros((height, width, 3), np.uint8)
        image[..., 0], image[..., 1], image[..., 2] = column, np.arange(height)[:, None] / height * 255, 90
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "JPEG")
        return {"timestamp": stamp, "width": width, "height": height, "is_jpeg": True,
                "data": np.frombuffer(buffer.getvalue(), np.uint8)}

    def take_imu(self):
        """The 400 Hz samples since the last call, by the stand-in's clock."""
        first, last = getattr(self, "_imu_taken", 0), self._count(400)
        self._imu_taken = last
        index = np.arange(first, last)
        stamps = (EPOCH + index * 2_500_000).astype(np.uint64)
        accel = np.zeros((len(index), 3), np.float32)
        accel[:, 2] = 9.81
        return {"timestamp": stamps, "sequence": np.zeros(len(index), np.uint64),
                "host_time": 1_700_000_000.0 + index * 0.0025, "accel": accel,
                "gyro": np.zeros((len(index), 3), np.float32), "dropped": 0}

    def save_map(self, directory, file_name="map.bin", timeout_ms=0):
        self.saved.append((directory, file_name))
        return 0
