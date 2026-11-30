"""A voxel map that forgets what has moved.

Points are collected in cubes of `voxel` metres, each with a log-odds occupancy.
Two things take cubes out again:

* carve(): free-space carving by range-image differencing. A cube that lies in front
  of what the sensor sees now cannot be there any more.
* decay(): a new cube is on probation until it has been seen often enough. One that
  is not seen again in time vanishes, which clears the trail of a passing person
  without having to look there again.

Coordinates are metres in a world frame with Z up. The sensor looks along its own
x axis (x forward, y left, z up), like the Odin.
"""

from __future__ import annotations

import threading

import numpy as np

#: Sensor axes (x forward, y left, z up) to camera axes (x right, y down, z forward).
_SENSOR_TO_CAMERA = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], np.float32)
_OFFSET = 1 << 20           # 21 bits per axis


def _pack(cells: np.ndarray) -> np.ndarray:
    cells = np.clip(cells, 0, (1 << 21) - 1)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def _filter(image: np.ndarray, size: int, take: np.ufunc, outside) -> np.ndarray:
    """Minimum or maximum over a size x size window around each pixel, as an erosion or a dilation
    does; pixels outside the image do not count."""
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (size // 2, size // 2)
        lines = np.moveaxis(np.pad(image, pad, constant_values=outside), axis, 0)
        width = 1
        while width < size:                 # each step covers up to twice as many pixels
            step = min(width, size - width)
            lines = take(lines[:-step], lines[step:])
            width += step
        image = np.moveaxis(lines, 0, axis)
    return image


class VoxelMap:
    """Incremental voxel map with removal of moving objects."""

    L_HIT, L_MIN, L_MAX = 0.85, -2.0, 3.5
    # Virtual camera that the cloud and the map are compared in, about 101 degrees wide.
    WIDTH, HEIGHT, FOCAL = 320, 240, 131.25
    FIELD = 31              # pixels around an observation that count as looked at
    PROTECT = 21            # pixels around an observation in which what lies behind it is hidden

    def __init__(self, voxel: float = 0.04, carve_range: float = 4.5, block: float = 2.0):
        self.voxel = voxel
        self.carve_range = float(carve_range)
        self.carved_total = 0
        self.decayed_total = 0
        self.last_carved = np.empty((0, 3), np.float32)     # what the last carve() took out
        self._cells_per_block = max(1, round(block / voxel))
        # Boolean indexing counts first and copies then, so nothing may change in between.
        self._lock = threading.RLock()
        self._count = 0
        self._keys = np.empty(0, np.int64)
        self._xyz = np.empty((0, 3), np.float32)
        self._rgb = np.empty((0, 3), np.uint8)
        self._log_odds = np.empty(0, np.float32)
        self._alive = np.empty(0, bool)
        self._age = np.empty(0, np.int32)
        self._seen = np.empty(0, np.float64)
        self._block = np.empty(0, np.int64)
        self._sorted = np.empty(0, np.int64)                # the keys up to _n_sorted, in order
        self._order = np.empty(0, np.int64)
        self._n_sorted = 0
        self._candidates = np.empty(0, np.int64)            # cubes with too few hits so far
        self._hits = np.empty(0, np.int32)
        self._changed: set[int] = set()

    def __len__(self) -> int:
        return self._count

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """(xyz, rgb) of the whole map."""
        with self._lock:
            return self._xyz[self._alive], self._rgb[self._alive]

    def changed_blocks(self) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """The blocks that changed since the last call, with the points they hold now (maybe none)."""
        with self._lock:
            changed = np.fromiter(self._changed, np.int64, len(self._changed))
            self._changed.clear()
            at = np.flatnonzero(self._alive & np.isin(self._block, changed))
            at = at[np.argsort(self._block[at], kind="stable")]
            blocks, start = np.unique(self._block[at], return_index=True)
            result = {int(block): (self._xyz[part], self._rgb[part])
                      for block, part in zip(blocks, np.split(at, start[1:]))}
            empty = self._xyz[:0], self._rgb[:0]
            return {int(block): result.get(int(block), empty) for block in changed}

    def update(self, xyz: np.ndarray, rgb: np.ndarray, min_hits: int, now: float) -> int:
        """Add the points of a frame. A cube appears after `min_hits` frames that hit it. Returns how
        many appeared."""
        with self._lock:
            if not len(xyz):
                return 0
            keys, first = np.unique(self._key(xyz), return_index=True)
            xyz, rgb = xyz[first].astype(np.float32), rgb[first].astype(np.uint8)
            before = self._count
            found, at = self._lookup(keys)

            if found.any():
                old = at[found]
                was_dead = ~self._alive[old]
                self._log_odds[old] = np.minimum(self._log_odds[old] + self.L_HIT, self.L_MAX)
                self._age[old] += 1
                self._seen[old] = now
                revived = was_dead & (self._log_odds[old] > 0.0)
                if revived.any():
                    back = old[revived]
                    self._alive[back] = True
                    self._age[back] = min_hits
                    self._xyz[back] = xyz[found][revived]
                    self._rgb[back] = rgb[found][revived]
                    self._count += len(back)
                    self._changed.update(np.unique(self._block[back]).tolist())

            keys, xyz, rgb = keys[~found], xyz[~found], rgb[~found]
            if len(keys):
                if min_hits <= 1:
                    self._append(keys, xyz, rgb, self.L_HIT, 1, now)
                else:
                    self._update_candidates(keys, xyz, rgb, min_hits, now)
            return self._count - before

    def decay(self, now: float, promote_age: int = 15, ttl: float = 2.0) -> int:
        """Remove cubes seen fewer than `promote_age` times and not in the last `ttl` seconds."""
        with self._lock:
            gone = np.flatnonzero(self._alive & (self._age < promote_age) & (now - self._seen > ttl))
            self._remove(gone)
            self.decayed_total += len(gone)
            return len(gone)

    def carve(self, xyz: np.ndarray, pose: np.ndarray) -> int:
        """Remove the cubes that a cloud, seen from the sensor at `pose` (4x4), contradicts."""
        with self._lock:
            self.last_carved = self._xyz[:0]
            alive = np.flatnonzero(self._alive)
            if not len(alive) or not len(xyz):
                return 0
            rotation = _SENSOR_TO_CAMERA @ np.asarray(pose[:3, :3], np.float32).T
            position = np.asarray(pose[:3, 3], np.float32)

            # Depth image of the cloud, 20 m where it has nothing.
            shape = (self.HEIGHT, self.WIDTH)
            column, row, depth, _ = self._project((xyz - position) @ rotation.T)
            image = np.full(self.HEIGHT * self.WIDTH, 20.0, np.float32)
            np.minimum.at(image, row * self.WIDTH + column, depth)
            image = image.reshape(shape)
            observed = image < 19.0
            nearest = _filter(image, 3, np.minimum, np.inf)
            seen = _filter(observed, 3, np.logical_or, False)
            looked_at = _filter(observed, self.FIELD, np.logical_or, False)
            front = _filter(image, self.PROTECT, np.minimum, np.inf)
            seen_around = _filter(observed, self.PROTECT, np.logical_or, False)

            column, row, z, inside = self._project((self._xyz[alive] - position) @ rotation.T)
            alive = alive[inside]
            if not len(alive):
                return 0
            pixel = row, column
            near = np.clip(z, 0.0, 5.0)
            measured = nearest[pixel]
            # The sensor sees past the cube ...
            passed = seen[pixel] & (measured > 0.1) & (measured > z + 0.25 + 0.04 * near)
            # ... or looks there and gets nothing back.
            missed = ~seen[pixel] & (measured > 19.0) & looked_at[pixel] & (z + 0.25 < self.carve_range)
            # But something in front may hide it.
            hidden = seen_around[pixel] & (front[pixel] > 0.1) & (z > front[pixel] + 0.15 + 0.04 * near)
            gone = alive[(passed | missed) & ~hidden]
            self.last_carved = self._xyz[gone].copy()
            self._remove(gone)
            self.carved_total += len(gone)
            return len(gone)

    # ------------------------------------------------------------------ parts

    def _key(self, xyz: np.ndarray) -> np.ndarray:
        return _pack(np.floor(xyz / self.voxel).astype(np.int64) + _OFFSET)

    def _blocks_of(self, keys: np.ndarray) -> np.ndarray:
        mask = (1 << 21) - 1
        cells = np.stack([keys >> 42, (keys >> 21) & mask, keys & mask], axis=1)
        return _pack(cells // self._cells_per_block)

    def _project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(column, row, depth) of the points the virtual camera sees, and which ones those are."""
        ahead = np.flatnonzero(points[:, 2] > 0.1)
        points = points[ahead]
        column = (points[:, 0] * self.FOCAL / points[:, 2] + self.WIDTH / 2).astype(np.int32)
        row = (points[:, 1] * self.FOCAL / points[:, 2] + self.HEIGHT / 2).astype(np.int32)
        inside = (column >= 0) & (column < self.WIDTH) & (row >= 0) & (row < self.HEIGHT)
        return column[inside], row[inside], points[inside, 2], ahead[inside]

    def _remove(self, gone: np.ndarray) -> None:
        if len(gone):
            self._log_odds[gone] = self.L_MIN
            self._alive[gone] = False
            self._count -= len(gone)
            self._changed.update(np.unique(self._block[gone]).tolist())

    def _lookup(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which of the keys the map has, and where."""
        found = np.zeros(len(keys), bool)
        at = np.zeros(len(keys), np.int64)
        tail = self._keys[self._n_sorted:]
        tail_order = np.argsort(tail, kind="stable")
        for ordered, index in ((self._sorted, self._order), (tail[tail_order], self._n_sorted + tail_order)):
            if len(ordered):
                position = np.clip(np.searchsorted(ordered, keys), 0, len(ordered) - 1)
                hit = (ordered[position] == keys) & ~found
                found |= hit
                at[hit] = index[position[hit]]
        return found, at

    def _update_candidates(self, keys, xyz, rgb, min_hits: int, now: float) -> None:
        position = np.clip(np.searchsorted(self._candidates, keys), 0, max(0, len(self._candidates) - 1))
        known = (self._candidates[position] == keys) if len(self._candidates) else np.zeros(len(keys), bool)
        self._hits[position[known]] += 1
        promote = known.copy()
        promote[known] = self._hits[position[known]] >= min_hits
        if promote.any():
            self._append(keys[promote], xyz[promote], rgb[promote], self.L_HIT * min_hits, min_hits, now)
            keep = np.ones(len(self._candidates), bool)
            keep[position[promote]] = False
            self._candidates, self._hits = self._candidates[keep], self._hits[keep]
        if not known.all():
            self._candidates = np.concatenate((self._candidates, keys[~known]))
            self._hits = np.concatenate((self._hits, np.ones(int((~known).sum()), np.int32)))
            order = np.argsort(self._candidates, kind="stable")
            self._candidates, self._hits = self._candidates[order], self._hits[order]
        if len(self._candidates) > 400_000:
            keep = self._hits >= 2
            self._candidates, self._hits = self._candidates[keep], self._hits[keep]

    def _append(self, keys, xyz, rgb, log_odds: float, age: int, now: float) -> None:
        n = len(keys)
        blocks = self._blocks_of(keys)
        self._keys = np.concatenate((self._keys, keys))
        self._xyz = np.concatenate((self._xyz, xyz))
        self._rgb = np.concatenate((self._rgb, rgb))
        self._log_odds = np.concatenate((self._log_odds, np.full(n, log_odds, np.float32)))
        self._alive = np.concatenate((self._alive, np.ones(n, bool)))
        self._age = np.concatenate((self._age, np.full(n, age, np.int32)))
        self._seen = np.concatenate((self._seen, np.full(n, now, np.float64)))
        self._block = np.concatenate((self._block, blocks))
        self._count += n
        self._changed.update(np.unique(blocks).tolist())
        if len(self._keys) - self._n_sorted > 100_000:
            self._order = np.argsort(self._keys, kind="stable")
            self._sorted = self._keys[self._order]
            self._n_sorted = len(self._keys)
