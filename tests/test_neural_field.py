"""Neural height field: interface tests on synthetic terrain.

These check behaviour only (accuracy, gradient consistency, gap filling, shapes);
they say nothing about the model or loss. Fitting is skipped while `fit` raises
NotImplementedError. The tolerances are a bar comparable to the grid baseline
(~1 cm height RMSE with dense points); loosen them only with a reason.
"""

import numpy as np
import pytest
import torch

from terrain_localization.maps import NeuralHeightField
from terrain_localization.regions import Region

# UTM-sized coordinates on purpose: float32 spacing at 4.69e6 is 0.5 m. A model that
# evaluates in float32 UTM coordinates fails the finite-difference test (checked with a
# throwaway stand-in); the gentle plane alone would hide the rounding.
X0, Y0, SIZE = 318_000.0, 4_690_000.0, 20.0
REG = Region("synthetic", X0, Y0, SIZE, 1.0, 0.0, 0.0)
N_POINTS = 40_000


def plane(x, y):
    return 0.08 * (x - X0) - 0.04 * (y - Y0) + 50.0


def plane_grad(x, y):
    return np.full(np.shape(x), 0.08), np.full(np.shape(x), -0.04)


# Gaussian bump (0.3 m high, sigma 2.5 m) on the plane above.
BX, BY, AMP, SIG = X0 + 10.0, Y0 + 10.0, 0.3, 2.5


def bump(x, y):
    return plane(x, y) + AMP * np.exp(-((x - BX) ** 2 + (y - BY) ** 2) / (2 * SIG**2))


def bump_grad(x, y):
    g = AMP * np.exp(-((x - BX) ** 2 + (y - BY) ** 2) / (2 * SIG**2)) / SIG**2
    px, py = plane_grad(x, y)
    return px - g * (x - BX), py - g * (y - BY)


def _points(f, rng, noise=0.0, hole=None):
    x = rng.uniform(X0 - 1, X0 + SIZE + 1, N_POINTS)
    y = rng.uniform(Y0 - 1, Y0 + SIZE + 1, N_POINTS)
    if hole is not None:
        (ax, bx), (ay, by) = hole
        keep = ~((x > ax) & (x < bx) & (y > ay) & (y < by))
        x, y = x[keep], y[keep]
    return np.column_stack([x, y, f(x, y) + noise * rng.standard_normal(x.size)])


def _fit(points):
    torch.manual_seed(0)
    try:
        return NeuralHeightField(REG).fit(points)
    except NotImplementedError:
        pytest.skip("NeuralHeightField.fit not written yet")


def _queries(rng, n=2000, margin=1.0):
    return (
        rng.uniform(X0 + margin, X0 + SIZE - margin, n),
        rng.uniform(Y0 + margin, Y0 + SIZE - margin, n),
    )


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - b) ** 2)))


# Gap in the plane data: 3 x 3 m, off-centre.
HOLE = ((X0 + 12.0, X0 + 15.0), (Y0 + 4.0, Y0 + 7.0))


@pytest.fixture(scope="module")
def plane_field():
    return _fit(_points(plane, np.random.default_rng(1), hole=HOLE))


@pytest.fixture(scope="module")
def bump_field():
    return _fit(_points(bump, np.random.default_rng(2), noise=0.01))


def test_fit_returns_self():
    nf = NeuralHeightField(REG)
    torch.manual_seed(0)
    try:
        out = nf.fit(_points(plane, np.random.default_rng(3)))
    except NotImplementedError:
        pytest.skip("NeuralHeightField.fit not written yet")
    assert out is nf


def test_plane_at_utm_coordinates(plane_field):
    qx, qy = _queries(np.random.default_rng(10))
    h = plane_field.height(qx, qy)
    assert _rmse(h, plane(qx, qy)) < 0.02
    gx, gy = plane_field.gradient(qx, qy)
    px, py = plane_grad(qx, qy)
    assert np.sqrt(np.mean((gx - px) ** 2 + (gy - py) ** 2)) < 0.03


def test_bump_with_noisy_points(bump_field):
    qx, qy = _queries(np.random.default_rng(11))
    assert _rmse(bump_field.height(qx, qy), bump(qx, qy)) < 0.02
    gx, gy = bump_field.gradient(qx, qy)
    tx, ty = bump_grad(qx, qy)
    assert np.sqrt(np.mean((gx - tx) ** 2 + (gy - ty) ** 2)) < 0.05


def test_gradient_matches_finite_differences_of_height(bump_field):
    """gradient() must be the derivative of height(), whatever the model is."""
    qx, qy = _queries(np.random.default_rng(12), n=500)
    d = 0.05  # m; truncation error ~ d^2 / 6 * h''' is far below the tolerance
    fx = (bump_field.height(qx + d, qy) - bump_field.height(qx - d, qy)) / (2 * d)
    fy = (bump_field.height(qx, qy + d) - bump_field.height(qx, qy - d)) / (2 * d)
    gx, gy = bump_field.gradient(qx, qy)
    np.testing.assert_allclose(gx, fx, atol=5e-3)
    np.testing.assert_allclose(gy, fy, atol=5e-3)


def test_gap_is_filled(plane_field):
    rng = np.random.default_rng(13)
    (ax, bx), (ay, by) = HOLE
    qx, qy = rng.uniform(ax, bx, 300), rng.uniform(ay, by, 300)
    h = plane_field.height(qx, qy)
    assert np.all(np.isfinite(h))
    assert np.max(np.abs(h - plane(qx, qy))) < 0.05


def test_output_shape_and_dtype(plane_field):
    rng = np.random.default_rng(14)
    qx = rng.uniform(X0 + 1, X0 + SIZE - 1, (3, 4))
    qy = rng.uniform(Y0 + 1, Y0 + SIZE - 1, (3, 4))
    h = plane_field.height(qx, qy)
    gx, gy = plane_field.gradient(qx, qy)
    for a in (h, gx, gy):
        assert isinstance(a, np.ndarray) and a.shape == (3, 4) and a.dtype == np.float64
