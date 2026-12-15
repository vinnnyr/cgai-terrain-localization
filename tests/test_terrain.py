"""Checkpoint 1: Terrain.height / Terrain.gradient against analytic surfaces."""

import numpy as np
import pytest

from terrain_localization.terrain import Terrain

# A small synthetic grid with a UTM-like origin and the real 0.25 m cell size, so
# any mix-up of rows/cols, y sign, half-cell offset or cell scaling shows up.
LEFT, TOP, CELL, ROWS, COLS = 469_500.0, 7_197_450.0, 0.25, 60, 80


def make(fn) -> Terrain:
    r, c = np.mgrid[:ROWS, :COLS]
    t = Terrain(np.zeros((ROWS, COLS)), LEFT, TOP, CELL)
    x, y = t.cell_centre(r, c)
    t.z = fn(x - LEFT, y - TOP)  # local coords keep the polynomial well conditioned
    return t


def interior_points(n=500, seed=0):
    """Random off-grid points at least 3 cells from every edge."""
    rng = np.random.default_rng(seed)
    x = LEFT + rng.uniform(3, COLS - 3, n) * CELL
    y = TOP - rng.uniform(3, ROWS - 3, n) * CELL
    return x, y


def test_plane():
    a, b, c = 0.3, -0.7, 200.0
    t = make(lambda x, y: a * x + b * y + c)
    x, y = interior_points()
    np.testing.assert_allclose(t.height(x, y), a * (x - LEFT) + b * (y - TOP) + c, atol=1e-9)
    gx, gy = t.gradient(x, y)
    np.testing.assert_allclose(gx, a, atol=1e-9)
    np.testing.assert_allclose(gy, b, atol=1e-9)


def test_paraboloid():
    k, x0, y0 = 0.05, 10.0, -7.0  # vertex inside the grid
    t = make(lambda x, y: k * ((x - x0) ** 2 + (y - y0) ** 2))
    x, y = interior_points()
    u, v = x - LEFT - x0, y - TOP - y0
    np.testing.assert_allclose(t.height(x, y), k * (u**2 + v**2), atol=1e-9)
    gx, gy = t.gradient(x, y)
    np.testing.assert_allclose(gx, 2 * k * u, atol=1e-9)
    np.testing.assert_allclose(gy, 2 * k * v, atol=1e-9)


def test_passes_through_cell_centres():
    t = make(lambda x, y: np.sin(x) * np.cos(0.5 * y))
    r, c = np.array([5, 30, 50]), np.array([7, 40, 70])
    np.testing.assert_allclose(t.height(*t.cell_centre(r, c)), t.z[r, c], atol=1e-12)


def test_shapes_broadcast():
    t = make(lambda x, y: x + y)
    x, y = interior_points(12)
    assert t.height(x.reshape(3, 4), y.reshape(3, 4)).shape == (3, 4)
    assert np.isscalar(t.height(x[0], y[0])) or t.height(x[0], y[0]).shape == ()


@pytest.mark.parametrize("where", ["outside", "edge", "nodata"])
def test_invalid_is_nan(where):
    t = make(lambda x, y: x + y)
    x, y = t.cell_centre(np.array(30), np.array(40))
    if where == "outside":
        x = LEFT - 1.0
    elif where == "edge":
        x, y = t.cell_centre(np.array(0), np.array(0))  # stencil hangs off the grid
    else:
        t.z[31, 41] = np.nan  # inside the 4x4 stencil of a point just SE of centre (30, 40)
        x, y = x + 0.1, y - 0.1
    assert np.isnan(t.height(x, y))
    assert np.isnan(t.gradient(x, y)[0])
