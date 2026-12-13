"""Checkpoint 4: the vectorized marcher agrees with the single-ray one."""

import numpy as np
import pytest

from terrain_localization.march import march_rays
from terrain_localization.raymarch import HIT, march_ray


def random_dirs(n, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def wavy(x, y):
    """Smooth bumpy terrain; |grad h| <= 0.3 * 2 + 0.2 * 3 = 1.2."""
    x, y = np.asarray(x), np.asarray(y)
    return 0.3 * np.sin(2 * x) + 0.2 * np.cos(3 * y) + 0.05 * x


def test_matches_single_ray_marcher():
    o = np.array([0.0, 0.0, 1.0])
    d = random_dirs(300)
    t, st = march_rays(wavy, o, d, L=1.2, max_range=40.0)
    for i in range(len(d)):
        t1, s1 = march_ray(wavy, o, d[i], L=1.2, max_range=40.0)
        assert st[i] == s1
        if s1 == HIT:
            assert abs(t[i] - t1) < 1e-3


def test_tilted_plane_hits_on_plane():
    a, b = 0.15, -0.25

    def plane(x, y):
        return a * np.asarray(x) + b * np.asarray(y)

    o = np.array([3.0, -2.0, plane(3.0, -2.0) + 0.7])
    d = random_dirs(2000, seed=1)
    t, st = march_rays(plane, o, d, L=np.hypot(a, b), max_range=200.0)
    hit = st == HIT
    assert hit.sum() > 500
    p = o + t[hit, None] * d[hit]
    assert np.abs(p[:, 2] - plane(p[:, 0], p[:, 1])).max() < 1e-3


@pytest.mark.parametrize("max_step", [np.inf, 0.5])
def test_narrow_bump_not_tunnelled(max_step):
    hgt, s = 0.30, 0.05

    def bump(x, y):
        return hgt * np.exp(-((np.asarray(x) - 10.0) ** 2) / (2 * s * s)) + 0 * np.asarray(y)

    x0 = np.linspace(0, 0.28, 29)
    d = np.array([[1.0, 0.0, 0.0]])
    for x in x0:  # one origin per call: rays share an origin
        _, st = march_rays(
            bump,
            np.array([x, 0.0, 0.28]),
            d,
            L=hgt / s * np.exp(-0.5),
            max_range=50.0,
            max_step=max_step,
        )
        assert st[0] == HIT
