"""Checkpoint 3: single-ray march and bisection against analytic surfaces."""

import numpy as np
import pytest

from terrain_localization.raymarch import HIT, INVALID, MISS, bisect_hit, march_ray


def unit(*v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


# --- Tilted plane: hit is on the plane and matches the analytic t to < 1 mm ------

A, B, C = 0.15, -0.25, 100.0  # h = A x + B y + C, ~16 deg steepest slope


def plane(x, y):
    return A * np.asarray(x) + B * np.asarray(y) + C


def plane_t(o, d):
    """f(t) = f0 + t (d_z - A d_x - B d_y) = 0."""
    f0 = o[2] - plane(o[0], o[1])
    return f0 / (A * d[0] + B * d[1] - d[2])


L_PLANE = np.hypot(A, B)


@pytest.mark.parametrize(
    "d",
    [
        unit(0, 0, -1),  # straight down
        unit(1, 0, -0.3),  # toward rising ground (+x rises since A > 0)
        unit(-1, 0, -0.3),  # away from rising ground (-x falls), steeper than the slope
        unit(1, 0, -0.02),  # grazing, toward rising ground
        unit(0.3, -1, -0.1),  # mostly -y, which rises since B < 0
        unit(-0.6, -0.8, -0.2),
    ],
)
def test_plane_hit(d):
    o = np.array([3.0, -2.0, plane(3.0, -2.0) + 0.7])  # 0.7 m above the plane
    t_true = plane_t(o, d)
    t, status = march_ray(plane, o, d, L=L_PLANE, max_range=200.0)
    assert status == HIT
    p = o + t * d
    assert abs(p[2] - plane(p[0], p[1])) < 1e-3  # on the plane to < 1 mm
    assert abs(t - t_true) < 1e-3


def test_plane_miss_beyond_max_range():
    o = np.array([0.0, 0.0, plane(0, 0) + 0.7])
    d = unit(-1, 0, -0.16)  # -x falls at slope 0.15, the ray at 0.16: meets it ~70 m out
    assert plane_t(o, d) > 50
    t, status = march_ray(plane, o, d, L=L_PLANE, max_range=50.0)
    assert status == MISS and np.isnan(t)


def test_upward_ray_misses():
    o = np.array([0.0, 0.0, plane(0, 0) + 0.7])
    t, status = march_ray(plane, o, unit(0, 1, 0.5), L=L_PLANE, max_range=100.0)
    assert status == MISS and np.isnan(t)


def test_origin_below_ground_is_invalid():
    o = np.array([0.0, 0.0, plane(0, 0) - 0.1])
    _, status = march_ray(plane, o, unit(1, 0, -0.1), L=L_PLANE, max_range=100.0)
    assert status == INVALID


def test_nodata_is_invalid():
    def holey(x, y):  # terrain unknown for x > 5
        return np.where(np.asarray(x) > 5.0, np.nan, 0.0)

    o = np.array([0.0, 0.0, 0.7])
    t, status = march_ray(holey, o, unit(1, 0, -0.01), L=0.0, max_range=100.0)
    assert status == INVALID and np.isnan(t)


# --- Narrow bump: a grazing ray must hit it, not tunnel through -------------------

BUMP_X, BUMP_H, BUMP_S = 10.0, 0.30, 0.05  # Gaussian bump on flat ground at z = 0
L_BUMP = BUMP_H / BUMP_S * np.exp(-0.5)  # max slope of a Gaussian, ~3.6


def bump(x, y):
    return BUMP_H * np.exp(-((np.asarray(x) - BUMP_X) ** 2) / (2 * BUMP_S**2)) + 0 * y


@pytest.mark.parametrize("x0", [0.0, 0.013, 0.037, 0.071, 0.1])
def test_bump_not_tunnelled(x0):
    """Horizontal ray at z = 0.28 skims the 0.30 m bump where it is only 4 cm wide."""
    z = 0.28
    x_hit = BUMP_X - BUMP_S * np.sqrt(2 * np.log(BUMP_H / z))  # front face at height z
    o, d = np.array([x0, 0.0, z]), unit(1, 0, 0)
    t, status = march_ray(bump, o, d, L=L_BUMP, max_range=50.0)
    assert status == HIT
    assert abs((o + t * d)[0] - x_hit) < 1e-3


def test_naive_step_does_tunnel():
    """Sanity check of the test itself: with L = 0 (step = f) some start offsets
    jump over the 4 cm-wide crossing with ~28 cm steps. If this fails, the bump
    test above is too easy to mean anything."""
    misses = 0
    for x0 in np.linspace(0, 0.28, 29):
        _, status = march_ray(bump, np.array([x0, 0.0, 0.28]), unit(1, 0, 0), 0.0, 50.0)
        misses += status == MISS
    assert misses > 0


# --- Bisection on its own ---------------------------------------------------------


def test_bisect_tolerance():
    o, d = np.array([0.0, 0.0, plane(0, 0) + 0.7]), unit(1, 0.5, -0.4)
    t_true = plane_t(o, d)
    t = bisect_hit(plane, o, d, t_true - 0.3, t_true + 0.2, tol=1e-4)
    assert abs(t - t_true) < 1e-4
