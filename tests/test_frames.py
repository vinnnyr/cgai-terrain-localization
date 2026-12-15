"""Checkpoint 5: sensor -> body -> world, using an exact ray-plane caster."""

import numpy as np

from terrain_localization.frames import rotation, sensor_rays
from terrain_localization.sensor import OS1_32

MOUNT = np.array([0.0, 0.0, 0.70])


def cast_plane(a, b, c, origin, dirs, max_range=90.0):
    """Exact hit range on z = a x + b y + c; NaN for misses."""
    f0 = origin[2] - (a * origin[0] + b * origin[1] + c)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = f0 / (a * dirs[..., 0] + b * dirs[..., 1] - dirs[..., 2])
    return np.where((t > 0) & (t <= max_range), t, np.nan)


def test_rotation_axes():
    """Yaw turns +x toward +y; positive pitch tips the nose down; positive roll lifts the left."""
    np.testing.assert_allclose(rotation(0, 0, np.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert (rotation(0, 0.1, 0) @ [1, 0, 0])[2] < 0
    assert (rotation(0.1, 0, 0) @ [0, 1, 0])[2] > 0
    R = rotation(0.3, -0.2, 2.0)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_flat_scan_symmetric_about_heading():
    """On flat ground at yaw 30 deg, the hit at azimuth +a mirrors the hit at -a
    across the heading line."""
    yaw = np.radians(30.0)
    pose = np.array([5.0, -3.0, 0.0, 0.0, 0.0, yaw])
    o, d = sensor_rays(pose, MOUNT, OS1_32.directions())
    t = cast_plane(0, 0, 0, o, d)
    p = o + t[..., None] * d - pose[:3]
    local = p @ rotation(0, 0, yaw)  # world -> heading-aligned frame (R^T p)
    j = np.arange(OS1_32.n_azimuth)
    mirror = local[:, (-j) % OS1_32.n_azimuth] * [1, -1, 1]
    hit = np.isfinite(t)
    assert hit.sum() > 10_000
    np.testing.assert_allclose(local[hit], mirror[hit], atol=1e-9)
    np.testing.assert_allclose(np.nanmean(local[..., 1]), 0, atol=1e-9)


def test_scan_tilts_with_the_robot():
    """Robot pitched and rolled to match a tilted plane: in the sensor frame the
    plane is flat, z = -0.70, exactly as on level ground."""
    a, b = 0.12, -0.08  # plane z = a x + b y
    yaw = np.radians(-40.0)
    # Slopes along the heading (forward) and to the left, then the matching attitude.
    fwd = a * np.cos(yaw) + b * np.sin(yaw)
    left = -a * np.sin(yaw) + b * np.cos(yaw)
    pitch, roll = -np.arctan(fwd), np.arctan2(left, np.hypot(1, fwd))
    pose = np.array([2.0, 1.0, a * 2 + b * 1, roll, pitch, yaw])
    R = rotation(roll, pitch, yaw)
    np.testing.assert_allclose(R[:, 2], np.array([-a, -b, 1]) / np.sqrt(1 + a * a + b * b))

    dirs = OS1_32.directions()
    o, d = sensor_rays(pose, MOUNT, dirs)
    t = cast_plane(a, b, 0, o, d)
    z_sensor = (t[..., None] * dirs)[..., 2]  # hit point in the sensor frame
    hit = np.isfinite(t)
    np.testing.assert_allclose(z_sensor[hit], -0.70, atol=1e-9)
