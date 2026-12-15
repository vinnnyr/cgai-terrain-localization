"""E1 harness: grid baseline and evaluation on synthetic data."""

import numpy as np

from terrain_localization.evaluate import EvalGrid, evaluate
from terrain_localization.maps import GridMap
from terrain_localization.regions import Region

REG = Region("test", 1000.0, 2000.0, 20.0, 1.0, 0.0, 0.0)


def plane(x, y):
    return 0.1 * (x - 1000) - 0.05 * (y - 2000) + 50.0


def test_grid_map_recovers_plane_and_fills_gaps():
    rng = np.random.default_rng(0)
    x = rng.uniform(998, 1022, 200_000)
    y = rng.uniform(1998, 2022, 200_000)
    hole = (x > 1008) & (x < 1010) & (y > 2008) & (y < 2010)  # 2 x 2 m gap
    pts = np.column_stack([x, y, plane(x, y)])[~hole]
    m = GridMap(pts, REG, cell=0.25, margin=2.0)
    assert 0 < m.empty_fraction < 0.02
    qx, qy = rng.uniform(1001, 1019, 500), rng.uniform(2001, 2019, 500)
    # Cell means of a plane sit at the cell's point centroid, not its centre: ~1 cm.
    np.testing.assert_allclose(m.height(qx, qy), plane(qx, qy), atol=0.02)
    # That ~2 mm per-cell jitter, differentiated over 0.25 m cells, gives slope noise
    # of up to ~0.04 at single points; check its RMS.
    gx, gy = m.gradient(qx, qy)
    assert np.sqrt(np.mean((gx - 0.1) ** 2 + (gy + 0.05) ** 2)) < 0.02


class Exact:
    def height(self, x, y):
        return plane(x, y)

    def gradient(self, x, y):
        return np.full(np.shape(x), 0.1), np.full(np.shape(x), -0.05)


class Offset(Exact):
    def height(self, x, y):
        return plane(x, y) + 0.03


def _grid():
    x = np.linspace(1000.5, 1019.5, 50)
    y = np.full(50, 2010.0)
    gx, gy = Exact().gradient(x, y)
    return EvalGrid(REG, x, y, plane(x, y), gx, gy, cell=np.arange(50))


DENSITY = np.repeat([0, 2, 50, 500], [10, 10, 15, 15])  # points per cell


def test_evaluate_exact_map_has_zero_error_and_bins_partition():
    res = evaluate(Exact(), _grid(), DENSITY)
    assert res["all"]["height_rmse"] == 0 and res["all"]["gradient_rmse"] == 0
    assert [b["n"] for b in res["by_density"] if b["n"]] == [10, 10, 15, 15]


def test_evaluate_reports_height_offset():
    res = evaluate(Offset(), _grid(), DENSITY)
    assert abs(res["all"]["height_rmse"] - 0.03) < 1e-9
    assert abs(res["all"]["height_bias"] - 0.03) < 1e-9
