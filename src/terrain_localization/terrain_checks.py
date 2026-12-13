"""Data-quality and observability checks on the Midnight Sun DTM.

1. Flight-line stripe test: real thermokarst relief has no preferred direction or
   spacing; lidar strip-misalignment artefacts are parallel to the flight lines and
   repeat at the line spacing (~42 m here: 60 m AGL, ~85 m L1 swath, 50% sidelap).
   - directional_variance: variance of the residual's derivative vs azimuth.
   - angular_spectrum: whitened 2-D power vs feature azimuth, per open tile.
   - profile_autocorrelation: residual averaged along an azimuth, autocorrelated
     across it, to look for a repeat at the line spacing.
2. Uniqueness test (hypothesis H4): normalised cross-correlation (NCC) of a patch of
   the detrended DTM against all shifts within a search radius. One sharp peak means
   the spot can be localised; an elongated lobe ("ridge") means one direction can't
   be pinned down; a strong secondary peak means aliasing.

Note: the uniqueness test is a noiseless self-match, so it measures ambiguity
(multi-modality and lobe shape), not achievable accuracy under sensor noise.
See notes.txt, methodology sections 8-9.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.signal import fftconvolve

from terrain_localization import open_ground as og


@dataclass
class Surface:
    z: np.ndarray  # DTM, NaN where nodata
    mask: np.ndarray  # drivable (open, measured) ground
    px: float  # cell size, m
    left: float  # UTM easting of the grid's west edge
    top: float  # UTM northing of the grid's north edge


def load(cell: float = 0.5) -> Surface:
    """DTM averaged to `cell` m, and the drivable-area mask on the same grid."""
    grid = og.vegetation_height(cell)
    mask = og.open_ground_steps(grid, og.fetch_course_boundary(grid), og.Params())["filled"]
    with rasterio.open(og.DTM) as s:
        z = s.read(1, masked=True, out_shape=grid.height.shape, resampling=Resampling.average)
    z = np.where(z.mask, np.nan, z.data)
    left, _, _, top = grid.extent
    return Surface(z, mask & np.isfinite(z), grid.cell, left, top)


def nan_gaussian(a: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs (normalised convolution)."""
    w = ndimage.gaussian_filter(np.isfinite(a).astype(float), sigma_px)
    v = ndimage.gaussian_filter(np.nan_to_num(a), sigma_px)
    return v / np.where(w > 0, w, np.nan)


def residual(s: Surface, detrend_m: float) -> np.ndarray:
    """DTM minus its Gaussian-smoothed self (high-pass); 0 outside the mask."""
    r = s.z - nan_gaussian(s.z, detrend_m / s.px)
    return np.where(s.mask, r, 0.0)


# --- 1. Stripe test ---------------------------------------------------------------


def directional_variance(s: Surface, r: np.ndarray, inset_m: float = 5.0):
    """(azimuths deg, variance of d(residual)/ds along each azimuth), inside the mask.

    The smoothest azimuth is the direction features run along; the max/min ratio is
    the anisotropy (1 = isotropic).
    """
    inner = ndimage.binary_erosion(s.mask, iterations=max(1, round(inset_m / s.px)))
    gy, gx = np.gradient(np.where(s.mask, r, np.nan), s.px)
    g_north, g_east = -gy[inner], gx[inner]
    az = np.arange(0, 180, 5)
    th = np.radians(az)
    var = np.array([np.nanvar(g_north * np.cos(t) + g_east * np.sin(t)) for t in th])
    return az, var


def open_tiles(s: Surface, size_m: float = 128, min_open: float = 0.93) -> list[tuple[int, int]]:
    """Top-left (row, col) of mostly-open square tiles, greedily non-overlapping (>=25%)."""
    T = round(size_m / s.px)
    H, W = s.mask.shape
    cs = np.pad(s.mask.astype(int).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    step = max(1, T // 16)
    cands = []
    for i in range(0, H - T, step):
        for j in range(0, W - T, step):
            f = (cs[i + T, j + T] - cs[i, j + T] - cs[i + T, j] + cs[i, j]) / T / T
            if f >= min_open:
                cands.append((f, i, j))
    chosen: list[tuple[int, int]] = []
    for _, i, j in sorted(cands, reverse=True):
        if all(abs(i - a) >= 0.75 * T or abs(j - b) >= 0.75 * T for a, b in chosen):
            chosen.append((i, j))
    return chosen


def angular_spectrum(s, tiles, size_m=128, wavelengths=(8.0, 20.0), bin_deg=10):
    """Whitened power vs feature azimuth (0=N, 90=E) per tile; 1.0 = isotropic.

    Each tile is plane-detrended and Hann-windowed. Power is divided by the mean of
    its frequency ring before binning, so the red spectrum of terrain does not let a
    few long-wavelength FFT cells dominate. Returns (bin edges, array tiles x bins).
    """
    T = round(size_m / s.px)
    f = np.fft.fftfreq(T, s.px)
    fy, fx = f[:, None], f[None, :]
    k = np.hypot(fx, fy)
    wl = np.where(k > 0, 1 / np.where(k > 0, k, 1), np.inf)
    az = (np.degrees(np.arctan2(fx, -fy)) + 90) % 180  # feature direction = wavevector + 90
    ring = np.round(k * T * s.px).astype(int)
    band = (wl >= wavelengths[0]) & (wl <= wavelengths[1])
    win = np.outer(np.hanning(T), np.hanning(T))
    bins = np.arange(0, 181, bin_deg)
    yy, xx = np.mgrid[:T, :T]
    out = []
    for i, j in tiles:
        t, mm = s.z[i : i + T, j : j + T], s.mask[i : i + T, j : j + T]
        A = np.c_[xx[mm], yy[mm], np.ones(mm.sum())]
        c, *_ = np.linalg.lstsq(A, t[mm], rcond=None)
        r = np.where(mm, t - (c[0] * xx + c[1] * yy + c[2]), 0.0)
        P = np.abs(np.fft.fft2(r * win)) ** 2
        ring_mean = np.bincount(ring.ravel(), P.ravel()) / np.maximum(np.bincount(ring.ravel()), 1)
        Pn = P / ring_mean[ring]
        tot, _ = np.histogram(az[band], bins, weights=Pn[band])
        cnt, _ = np.histogram(az[band], bins)
        out.append(tot / cnt)
    return bins, np.array(out)


def profile_autocorrelation(s: Surface, r: np.ndarray, feature_az: float, inset_m: float = 5.0):
    """Average the residual along `feature_az` into a 1 m profile across it; return its
    autocorrelation by lag (m). Flight-line artefacts would peak at the line spacing."""
    inner = ndimage.binary_erosion(s.mask, iterations=max(1, round(inset_m / s.px)))
    rows, cols = np.nonzero(inner)
    east, north = cols * s.px, -rows * s.px
    a = np.radians(feature_az + 90)
    u = np.round(east * np.sin(a) + north * np.cos(a)).astype(int)
    u -= u.min()
    cnt = np.bincount(u)
    prof = (np.bincount(u, r[rows, cols]) / np.maximum(cnt, 1))[cnt > 200]
    prof = prof - prof.mean()
    ac = np.correlate(prof, prof, "full")[len(prof) - 1 :]
    return ac / ac[0]


# --- 2. Uniqueness test ------------------------------------------------------------


def ncc_surface(r: np.ndarray, i: int, j: int, patch_px: int, search_px: int) -> np.ndarray:
    """NCC of the patch at (i, j) against every shift within +-search_px (centre = 0)."""
    P, S = patch_px, search_px
    t0 = r[i : i + P, j : j + P] - r[i : i + P, j : j + P].mean()
    reg = r[i - S : i + P + S, j - S : j + P + S]
    ones = np.ones((P, P))
    num = fftconvolve(reg, t0[::-1, ::-1], "valid")
    s1 = fftconvolve(reg, ones, "valid")
    s2 = fftconvolve(reg**2, ones, "valid")
    den = np.sqrt(np.maximum(s2 - s1**2 / P**2, 1e-12)) * np.sqrt((t0**2).sum())
    return num / den


def peak_metrics(C: np.ndarray, px: float) -> dict:
    """Shape of the central NCC lobe and the strongest separate secondary peak.

    minor/major: 1-sigma widths (m) of the connected NCC > 0.5 lobe around zero shift.
    second: highest local maximum (3 m neighbourhood) outside that main lobe and away
    from the search border, i.e. a separate false match; NaN if none. (Local maxima
    inside an elongated lobe are ridge continuations, not aliases.)
    """
    S = C.shape[0] // 2
    yy, xx = np.mgrid[-S : S + 1, -S : S + 1] * px
    rad = np.hypot(xx, yy)
    lbl = ndimage.label(C > 0.5)[0]
    lobe = lbl == lbl[S, S]
    cov = np.cov(np.c_[xx[lobe], yy[lobe]].T, aweights=C[lobe])
    minor, major = np.sqrt(np.sort(np.linalg.eigvalsh(cov)))
    size = max(3, round(3 / px) | 1)
    lm = (C == ndimage.maximum_filter(C, size=size)) & (rad > 1) & ~lobe
    lm[:2], lm[-2:], lm[:, :2], lm[:, -2:] = False, False, False, False
    second = C[lm].max() if lm.any() else np.nan
    return {"minor": minor, "major": major, "second": second}


def uniqueness_grid(
    s: Surface,
    r: np.ndarray,
    patch_m: float = 50,
    search_m: float = 20,
    step_m: float = 25,
    min_open: float = 0.9,
):
    """Run the NCC test on patches every `step_m`; returns a list of dicts with
    UTM centre (e, n), the row/col of the patch and peak_metrics."""
    P, S, st = round(patch_m / s.px), round(search_m / s.px), round(step_m / s.px)
    H, W = r.shape
    out = []
    for i in range(S, H - P - S, st):
        for j in range(S, W - P - S, st):
            if s.mask[i - S : i + P + S, j - S : j + P + S].mean() < min_open:
                continue
            m = peak_metrics(ncc_surface(r, i, j, P, S), s.px)
            m.update(i=i, j=j, e=s.left + (j + P / 2) * s.px, n=s.top - (i + P / 2) * s.px)
            out.append(m)
    return out
