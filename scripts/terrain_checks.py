"""Flight-line stripe test and patch-uniqueness test on the Midnight Sun DTM.

Prints the numbers recorded in notes.txt (methodology sections 8-9) and writes
figures to data/derived/midnight_sun/checks/.

Usage:
    uv run scripts/terrain_checks.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from terrain_localization import open_ground as og  # noqa: E402
from terrain_localization import terrain_checks as tc  # noqa: E402

OUT = og.DERIVED / "checks"
LINE_SPACING_M = 42  # 60 m AGL, ~85 m Zenmuse L1 swath, 50% sidelap


def stripe_test(s: tc.Surface) -> None:
    print("== 1. Flight-line stripe test")
    for d in (5, 10, 25):
        az, var = tc.directional_variance(s, tc.residual(s, d))
        print(
            f"  detrend {d:>2} m: derivative-variance anisotropy"
            f" max/min {var.max() / var.min():.2f}"
            f" (features run along az {az[var.argmin()]}, roughest across az {az[var.argmax()]})"
        )

    tiles = tc.open_tiles(s)
    print(f"  {len(tiles)} open 128 m tiles; whitened angular power, 1.0 = isotropic:")
    for band in ((2, 8), (8, 20), (20, 60)):
        bins, A = tc.angular_spectrum(s, tiles, wavelengths=band)
        peaks = bins[A.argmax(1)]
        print(
            f"    {band[0]:>2}-{band[1]:<2} m: site-mean max {A.mean(0).max():.2f} at az"
            f" {bins[A.mean(0).argmax()]}; per-tile peak az spread {sorted(set(peaks.tolist()))}"
        )

    r25 = tc.residual(s, 25)
    _, var = tc.directional_variance(s, r25)
    az = np.arange(0, 180, 5)[var.argmin()]
    for feat in (az, 50):
        ac = tc.profile_autocorrelation(s, r25, feat)
        lags = range(8, min(120, len(ac) - 1))
        peaks = [L for L in lags if ac[L] > ac[L - 1] and ac[L] > ac[L + 1] and ac[L] > 0.1]
        print(
            f"  profile across az-{feat} features: autocorr at {LINE_SPACING_M} m ="
            f" {ac[LINE_SPACING_M]:+.2f},"
            f" at {2 * LINE_SPACING_M} m = {ac[2 * LINE_SPACING_M]:+.2f};"
            f" peaks > 0.1 at lags {peaks}"
        )


def uniqueness_test(s: tc.Surface) -> None:
    print("\n== 2. Uniqueness test (50 m patch, +-20 m search, every 25 m, >=90% open)")
    for d in (25, 10):
        res = tc.uniqueness_grid(s, tc.residual(s, d))
        mi = np.array([x["minor"] for x in res])
        ma = np.array([x["major"] for x in res])
        sec = np.array([x["second"] for x in res])
        el = ma / mi
        print(
            f"  detrend {d:>2} m, {len(res)} locations:"
            f" no secondary peak {np.mean(np.isnan(sec)):.0%};"
            f" secondary NCC median {np.nanmedian(sec):.2f}, max {np.nanmax(sec):.2f};"
            f" lobe 1-sigma {np.median(mi):.1f} x {np.median(ma):.1f} m (median),"
            f" major p90 {np.percentile(ma, 90):.1f} m;"
            f" elongation median {np.median(el):.2f}, ridge (>3) {np.mean(el > 3):.0%}"
        )
        if d == 25:
            plot_uniqueness(s, res, d)


def plot_uniqueness(s: tc.Surface, res: list[dict], d: int) -> None:
    e = np.array([x["e"] for x in res])
    n = np.array([x["n"] for x in res])
    ma = np.array([x["major"] for x in res])
    el = ma / np.array([x["minor"] for x in res])
    H, W = s.mask.shape
    ext = (s.left, s.left + W * s.px, s.top - H * s.px, s.top)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), constrained_layout=True)
    for ax, val, lab, cmap, vr in (
        (axes[0], ma, "main-lobe width, weakest axis (m, 1σ)", "viridis", (2, 12)),
        (axes[1], el, "elongation major/minor (>3 = ridge)", "plasma", (1, 4)),
    ):
        ax.imshow(np.where(s.mask, 0.3, 1.0), cmap="gray", vmin=0, vmax=1, extent=ext)
        sc = ax.scatter(e, n, c=val, cmap=cmap, vmin=vr[0], vmax=vr[1], s=60, ec="k", lw=0.3)
        fig.colorbar(sc, ax=ax, shrink=0.7, label=lab)
        ax.ticklabel_format(useOffset=False, style="plain")
    axes[0].set_title(f"Uniqueness: 50 m patches, ±20 m search (detrend {d} m)")
    axes[1].set_title("Direction-ambiguous (ridge-like) locations")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "uniqueness_map.png", dpi=80)
    print(f"  wrote {OUT / 'uniqueness_map.png'}")


def main() -> None:
    s = tc.load(0.5)
    print(f"DTM at {s.px} m, drivable area {s.mask.sum() * s.px**2 / 1e4:.1f} ha\n")
    stripe_test(s)
    uniqueness_test(s)


if __name__ == "__main__":
    main()
