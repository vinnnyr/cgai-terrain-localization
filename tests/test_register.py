"""Registration: interface tests on synthetic terrain with exact (noise-free) scans.

These check behaviour only; they say nothing about how the residual or optimizer is
written. Skipped while `register` raises NotImplementedError.

What a height residual can observe (roll and pitch known):
- flat plane: z only. x, y and yaw leave every residual unchanged.
- tilted plane (gradient g): yaw, and the one combination dz - g . (dx, dy). Any
  shift with dz = g . (dx, dy) fits equally well (move along the slope and rise with
  it), so x along the slope is NOT recoverable on a plane alone; it needs curvature.
  The bumpy test checks that case.
"""

import numpy as np
import pytest

from terrain_localization.frames import rotation
from terrain_localization.register import register

# UTM-sized coordinates on purpose (float32 cannot hold them to centimetres).
X0, Y0 = 318_010.0, 4_690_010.0
ROLL, PITCH = np.radians(2.0), np.radians(-3.0)
TRUE = np.array([X0, Y0, 0.0, np.radians(30.0)])  # z set per surface
GX, GY = 0.06, -0.03  # tilted plane gradient (3.8 deg)


class Analytic:
    """A height map from closed-form height and gradient functions."""

    def __init__(self, h, g):
        self._h, self._g = h, g

    def height(self, x, y):
        return self._h(np.asarray(x, float), np.asarray(y, float))

    def gradient(self, x, y):
        return self._g(np.asarray(x, float), np.asarray(y, float))


def flat_h(x, y):
    return np.full(np.shape(x), 50.0)


def flat_g(x, y):
    return np.zeros(np.shape(x)), np.zeros(np.shape(x))


def tilt_h(x, y):
    return 50.0 + GX * (x - X0) + GY * (y - Y0)


def tilt_g(x, y):
    return np.full(np.shape(x), GX), np.full(np.shape(x), GY)


# Gaussian bumps (amplitude m, sigma m) on the tilted plane, so x-y is observable.
BUMPS = [(4.0, 3.0, 0.3, 2.0), (-5.0, 2.0, -0.25, 2.5), (1.0, -6.0, 0.2, 1.8), (-3, -4, 0.15, 2)]


def bumpy_h(x, y):
    h = tilt_h(x, y)
    for bx, by, a, s in BUMPS:
        h = h + a * np.exp(-((x - X0 - bx) ** 2 + (y - Y0 - by) ** 2) / (2 * s**2))
    return h


def bumpy_g(x, y):
    gx, gy = tilt_g(x, y)
    for bx, by, a, s in BUMPS:
        dx, dy = x - X0 - bx, y - Y0 - by
        e = a * np.exp(-(dx**2 + dy**2) / (2 * s**2)) / s**2
        gx, gy = gx - e * dx, gy - e * dy
    return gx, gy


FLAT, TILT, BUMPY = Analytic(flat_h, flat_g), Analytic(tilt_h, tilt_g), Analytic(bumpy_h, bumpy_g)


def scan(m, n=2000, seed=0):
    """True pose (x, y, z, yaw) and body-frame points on the surface m, 2-15 m around
    the robot. z is chosen so the body origin sits 0.1 m above the surface (arbitrary)."""
    rng = np.random.default_rng(seed)
    r, a = rng.uniform(2.0, 15.0, n), rng.uniform(-np.pi, np.pi, n)
    xw, yw = X0 + r * np.cos(a), Y0 + r * np.sin(a)
    pw = np.column_stack([xw, yw, m.height(xw, yw)])
    pose = TRUE.copy()
    pose[2] = float(m.height(X0, Y0)) + 0.1
    R = rotation(ROLL, PITCH, pose[3])
    return pose, (pw - pose[:3]) @ R  # rows: R^T (p_w - t)


def run(m, offset):
    pose, pts = scan(m)
    try:
        est, info = register(pts, (ROLL, PITCH), pose + np.asarray(offset, float), m)
    except NotImplementedError:
        pytest.skip("register not implemented yet")
    return pose, np.asarray(est, float), info


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_info_contents():
    _, est, info = run(TILT, [0.2, 0.1, 0.05, np.radians(1.0)])
    assert est.shape == (4,) and np.all(np.isfinite(est))
    assert {"iterations", "cost", "converged", "JtJ"} <= set(info)
    jtj = np.asarray(info["JtJ"])
    assert jtj.shape == (4, 4)
    np.testing.assert_allclose(jtj, jtj.T, atol=1e-9 * np.abs(jtj).max())
    assert np.linalg.eigvalsh(jtj).min() > -1e-9 * np.abs(jtj).max()


def test_flat_plane_recovers_z():
    # Offset in x, y, z, none in yaw; only z is observable on a flat plane.
    pose, est, info = run(FLAT, [0.4, -0.3, 0.3, 0.0])
    assert abs(est[2] - pose[2]) < 1e-3
    assert info["converged"]
    assert info["cost"] < 1e-8


def test_flat_plane_leaves_unobservable_states_alone():
    # x, y, yaw have zero gradient: a solver should not move them (no NaN, no drift).
    off = np.array([0.4, -0.3, 0.3, np.radians(2.0)])
    pose, est, info = run(FLAT, off)
    np.testing.assert_allclose(est[[0, 1]], (pose + off)[[0, 1]], atol=1e-3)
    assert abs(est[3] - (pose + off)[3]) < np.radians(0.01)
    w = np.linalg.eigvalsh(np.asarray(info["JtJ"]))
    assert w[2] < 1e-8 * w[3]  # rank 1: three unobservable directions


def test_tilted_plane_recovers_yaw_and_slope_combination():
    # Offset along the slope direction and in yaw. Yaw is observable; x along the
    # slope only through dz - g . (dx, dy), which must come back to zero.
    d = unit([GX, GY])
    off = np.array([*(0.5 * d), 0.0, np.radians(3.0)])
    pose, est, info = run(TILT, off)
    e = est - pose
    assert abs(e[3]) < np.radians(0.01)
    assert abs(e[2] - (GX * e[0] + GY * e[1])) < 1e-3
    assert info["cost"] < 1e-8


def test_tilted_plane_jtj_null_space():
    pose, est, info = run(TILT, [0.1, 0.1, 0.0, np.radians(0.5)])
    jtj = np.asarray(info["JtJ"])
    w = np.linalg.eigvalsh(jtj)
    assert w[1] < 1e-8 * w[3]  # rank 2
    across = unit([-GY, GX, 0.0, 0.0])  # along the contour
    along = unit([GX, GY, GX**2 + GY**2, 0.0])  # up the slope, rising with it
    for v in (across, along):
        assert v @ jtj @ v < 1e-8 * w[3]


@pytest.mark.parametrize("dist, yaw_deg", [(0.5, 2.0), (1.0, 5.0)], ids=["0.5m-2deg", "1m-5deg"])
def test_bumpy_tilted_plane_recovers_x_along_slope(dist, yaw_deg):
    # Bumps break the plane's ambiguity: the full pose comes back, including x along
    # the slope direction.
    d = unit([GX, GY])
    off = np.array([*(dist * d), 0.1, np.radians(yaw_deg)])
    pose, est, info = run(BUMPY, off)
    e = est - pose
    assert np.linalg.norm(e[:3]) < 1e-3
    assert abs(e[3]) < np.radians(0.01)
    assert info["converged"]
    assert np.linalg.eigvalsh(np.asarray(info["JtJ"]))[0] > 0
