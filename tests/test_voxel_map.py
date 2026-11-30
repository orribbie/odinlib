import numpy as np
import pytest

from odinlib.voxel_map import VoxelMap, _filter

RNG = np.random.default_rng(3)
AHEAD = np.eye(4)


def grey(points):
    return np.full((len(points), 3), 128, np.uint8)


def wall(distance, n=40_000, width=3.0):
    """A wall ahead of the sensor."""
    return np.c_[np.full(n, distance), RNG.uniform(-width, width, n), RNG.uniform(-1.5, 1.5, n)].astype(np.float32)


def panel(distance, y, n=4000):
    """A 0.4 m wide panel ahead of the sensor."""
    return np.c_[np.full(n, distance), y + RNG.uniform(-0.2, 0.2, n), RNG.uniform(-0.6, 0.6, n)].astype(np.float32)


def behind(points, hiding):
    """The points that are not hidden by the panel."""
    angle, edge = points[:, 1] / points[:, 0], hiding[:, 1] / hiding[:, 0]
    height, top = points[:, 2] / points[:, 0], hiding[:, 2] / hiding[:, 0]
    return points[~((angle > edge.min()) & (angle < edge.max()) & (height > top.min()) & (height < top.max()))]


def in_box(voxels, distance, margin=0.2):
    xyz, _ = voxels.points()
    return int((np.abs(xyz[:, 0] - distance) < margin).sum())


def test_one_point_per_cube_with_its_colour():
    voxels = VoxelMap(0.1)
    xyz = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [-0.01, 0.02, 0.03], [5.0, -7.0, 2.0]], np.float32)
    rgb = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3], [4, 4, 4]], np.uint8)
    assert voxels.update(xyz, rgb, 1, 0.0) == 3 and len(voxels) == 3
    points, colours = voxels.points()
    assert sorted(colours[:, 0].tolist()) == [1, 3, 4] and points.dtype == np.float32
    assert voxels.update(xyz + 0.001, rgb, 1, 0.1) == 0 and len(voxels) == 3


def test_min_hits():
    voxels = VoxelMap(0.1)
    xyz = np.array([[1.05, 0.05, 0.05], [2.05, 0.05, 0.05]], np.float32)
    assert voxels.update(xyz, grey(xyz), 3, 0.0) == 0
    assert voxels.update(xyz[:1], grey(xyz[:1]), 3, 0.1) == 0
    assert voxels.update(xyz, grey(xyz), 3, 0.2) == 1 and len(voxels) == 1
    assert voxels.update(xyz, grey(xyz), 3, 0.3) == 1 and len(voxels) == 2


def test_decay_drops_what_is_not_seen_again():
    voxels = VoxelMap(0.05)
    steady, passing = wall(3.0, 5000), panel(1.5, 0.0, 1000)
    voxels.update(np.concatenate([steady, passing]), grey(np.concatenate([steady, passing])), 1, 0.0)
    for step in range(1, 20):
        voxels.update(steady, grey(steady), 1, 0.1 * step)
    assert voxels.decay(1.9, ttl=2.0) == 0
    passing_cubes = in_box(voxels, 1.5)
    assert passing_cubes > 50
    assert voxels.decay(2.1, ttl=2.0) == passing_cubes == voxels.decayed_total
    assert in_box(voxels, 1.5) == 0 and in_box(voxels, 3.0) == len(voxels) > 1000
    assert voxels.decay(100.0, promote_age=15, ttl=2.0) == 0         # the wall has been seen often enough


def test_carve_removes_what_has_gone():
    voxels = VoxelMap(0.05)
    panel_there, back = panel(1.5, 0.0), wall(3.0)
    scene = np.concatenate([panel_there, behind(back, panel_there)])
    for step in range(20):
        voxels.update(scene, grey(scene), 1, 0.1 * step)
        voxels.carve(scene, AHEAD)
    cubes = in_box(voxels, 1.5)
    assert cubes > 100 and voxels.carved_total == 0                  # nothing moved yet
    assert voxels.carve(back, AHEAD) > 0.95 * cubes                  # now the wall is seen through it
    assert in_box(voxels, 1.5) < 0.05 * cubes and len(voxels.last_carved) == voxels.carved_total
    assert np.all(np.abs(voxels.last_carved[:, 0] - 1.5) < 0.1)


def test_carve_spares_what_is_hidden():
    voxels = VoxelMap(0.05)
    back = wall(3.0)
    for step in range(3):
        voxels.update(back, grey(back), 1, 0.1 * step)
    before = len(voxels)
    person = panel(1.5, 0.3)
    voxels.carve(np.concatenate([person, behind(back, person)]), AHEAD)
    assert len(voxels) > 0.995 * before                              # the wall behind a person stays


def test_carve_follows_the_pose():
    pose = np.eye(4)
    pose[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]                # looks along +y
    pose[:3, 3] = [10.0, 0.0, 1.0]
    turn = lambda points: (points @ pose[:3, :3].T + pose[:3, 3]).astype(np.float32)  # noqa: E731
    voxels = VoxelMap(0.05)
    gone, back = turn(panel(1.5, 0.0)), turn(wall(3.0))
    voxels.update(gone, grey(gone), 1, 0.0)
    cubes = len(voxels)
    assert voxels.carve(back, np.eye(4)) == 0                        # seen from elsewhere: no contradiction
    assert voxels.carve(back, pose) > 0.95 * cubes


def test_carved_cubes_come_back_when_seen_again():
    voxels = VoxelMap(0.05)
    thing, back = panel(1.5, 0.0), wall(3.0)
    voxels.update(thing, grey(thing), 1, 0.0)
    cubes = len(voxels)
    voxels.carve(back, AHEAD)
    assert len(voxels) < 0.05 * cubes
    for step in range(4):
        voxels.update(thing, grey(thing), 1, 1.0 + step)
    assert len(voxels) == cubes


def test_changed_blocks_add_up_to_the_map():
    voxels = VoxelMap(0.05, block=1.0)
    thing, back = panel(1.5, 0.0), wall(3.0)
    shown = {}

    def refresh():
        for block, (xyz, rgb) in voxels.changed_blocks().items():
            assert len(xyz) == len(rgb)
            shown[block] = xyz
        assert sum(len(xyz) for xyz in shown.values()) == len(voxels)
        assert not voxels.changed_blocks()

    voxels.update(thing, grey(thing), 1, 0.0)
    refresh()
    assert len(shown) > 1
    for xyz in shown.values():                                       # every block is at most 1 m wide
        assert np.all(np.ptp(xyz, axis=0) <= 1.0 + 1e-5)
    voxels.update(back, grey(back), 1, 0.1)
    refresh()
    voxels.carve(back, AHEAD)
    refresh()
    voxels.decay(100.0, ttl=2.0)
    refresh()
    assert len(voxels) == 0 and all(len(xyz) == 0 for xyz in shown.values())


def test_many_points_are_found_again():
    voxels = VoxelMap(0.05)
    for step in range(6):                                            # enough to pass the sorting threshold
        xyz = (RNG.random((60_000, 3)) * 20 + [20 * step, 0, 0]).astype(np.float32)
        new = voxels.update(xyz, grey(xyz), 1, float(step))
        assert new == len(np.unique(np.floor(xyz / 0.05), axis=0))
        assert voxels.update(xyz, grey(xyz), 1, float(step)) == 0
    assert voxels._n_sorted > 0


def test_empty_frames():
    voxels = VoxelMap(0.05)
    nothing = np.empty((0, 3), np.float32)
    assert voxels.update(nothing, grey(nothing), 2, 0.0) == 0
    assert voxels.carve(nothing, AHEAD) == 0 and voxels.decay(1.0) == 0 and voxels.changed_blocks() == {}
    thing = panel(1.5, 0.0)
    voxels.update(thing, grey(thing), 1, 0.0)
    assert voxels.carve(nothing, AHEAD) == 0 and len(voxels) > 0


@pytest.mark.parametrize("size", [3, 21, 31])
def test_filter_takes_the_window(size):
    image = RNG.random((40, 50)).astype(np.float32)
    half = size // 2
    expected = np.array([[image[max(0, r - half):r + half + 1, max(0, c - half):c + half + 1].min()
                          for c in range(50)] for r in range(40)])
    assert np.array_equal(_filter(image, size, np.minimum, np.inf), expected)
