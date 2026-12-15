"""Checkpoint 6: Husky resting on a tilted plane."""

import numpy as np

from terrain_localization.frames import rotation
from terrain_localization.husky import Husky, rest_on_terrain

A, B, C = 0.12, -0.08, 50.0  # plane z = A x + B y + C


def plane(x, y):
    return A * np.asarray(x) + B * np.asarray(y) + C


def test_husky_on_tilted_plane():
    """Body z-axis = plane normal, body x-axis lies in the plane, origin on the plane."""
    robot = Husky()
    x, y = np.array([0.0, 3.0, -2.0]), np.array([0.0, 1.0, 4.0])
    yaw = np.radians([0.0, 75.0, -140.0])
    poses = rest_on_terrain(plane, x, y, yaw, robot)
    normal = np.array([-A, -B, 1.0]) / np.sqrt(1 + A * A + B * B)
    for p in poses:
        R = rotation(*p[3:])
        np.testing.assert_allclose(R[:, 2], normal, atol=1e-12)
        fwd = R[:, 0]
        assert abs(fwd[2] - (A * fwd[0] + B * fwd[1])) < 1e-12  # heading in the plane
        np.testing.assert_allclose(np.arctan2(fwd[1], fwd[0]), p[5], atol=1e-12)
        np.testing.assert_allclose(p[2], plane(p[0], p[1]), atol=1e-12)


def test_husky_on_flat_ground_is_level():
    poses = rest_on_terrain(lambda x, y: 0 * x + 7.0, [1.0], [2.0], [0.4], Husky())
    np.testing.assert_allclose(poses[0], [1.0, 2.0, 7.0, 0.0, 0.0, 0.4], atol=1e-12)
