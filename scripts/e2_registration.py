"""E2: scan-to-map registration of the localization scans, grid vs. neural map.

Usage:
    uv run scripts/e2_registration.py                 (after scripts/e1_map_quality.py)
    uv run scripts/e2_registration.py --scans 5       (quick check: first 5 scans per region)
    --rp-sigma DEG, --max-range M: roll/pitch noise and a horizontal range cap on the scan
    points (default 0.1 deg, 30 m; --max-range 0 for no cap)

For each region, map (grid 0.25 m, neural field; both from E1, the neural fits from
E1's cache) and mapping spacing (5 m, 20 m): register each of the 30 localization
scans from 5 levels of initial offset and record the error after registration.

Per scan (the same for every map): the scan's points in the body frame (sensor + mount),
kept where they land inside the region under the true pose and within --max-range
(30 m) horizontally of the sensor, subsampled to --points (seeded).
Per scan (the same for every map and every offset level): roll and pitch are the true
values plus N(0, 0.1 deg), drawn once per scan so the levels differ only in the offset
(a 0.1 deg tilt error puts a point at 30 m range 5 cm off in height).
Per scan and level (the same for every map): the initial pose is the true one shifted
by the level's distance in a random x-y direction, +0.1 m in z, and the level's yaw
with a random sign.
Success at a level: the final pose is within 0.05 m (3-D) and 0.5 deg yaw of the same
scan's result at the smallest level (so the smallest level is 100% by definition): it
measures convergence to the same answer, not accuracy. Accuracy floor: the median final
error vs. the true pose at the smallest level, with roll/pitch noise (the level-0 runs)
and without it (an extra run per scan with the true roll and pitch).

Observability: each scan is also registered from its true pose with the true roll and
pitch; info["JtJ"] there gives the smallest eigenvalue and its eigenvector
(x, y, z in m, yaw in rad). For failed trials, the deviation from the level-0 result
is projected onto that vector.

Outputs:
    data/processed/e2/results.json
    figures/e2_registration.pdf    success rate vs. offset level, panel per region
    figures/e2_observability.pdf   smallest JtJ eigenvalue per scan; failures' error
                                   along its eigenvector vs. their total error
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from e1_map_quality import MAPS as E1_MAPS  # scripts/ is on sys.path when run as a script
from e1_map_quality import build

from terrain_localization.frames import rotation
from terrain_localization.husky import Husky
from terrain_localization.maps import REGION_NAMES, REGIONS_DIR, load_region
from terrain_localization.register import register
from terrain_localization.terrain import Terrain

OUT = Path("data/processed/e2")
FIG = Path("figures")
SPACINGS = (5.0, 20.0)
MAP_NAMES = ("grid", "neural")
LEVELS = [(0.25, 1.0), (0.5, 2.0), (1.0, 5.0), (2.0, 10.0), (4.0, 20.0)]  # (m, deg)
Z_OFFSET = 0.1  # m, added to every initial pose
RP_SIGMA = np.radians(0.1)  # roll/pitch noise
SUCCESS_T, SUCCESS_YAW = 0.05, np.radians(0.5)  # vs. the scan's level-0 result
MAX_RANGE = 30.0  # m, horizontal range cap on scan points
N_POINTS = 2000
SEED = 0
COLORS = {"grid": "#257de0", "neural": "#f47230"}  # same as E1
STYLE = {5.0: ("-", "o"), 20.0: ("--", "s")}  # spacing -> line style, marker
TEXT2 = "#666666"
TRUTH_COLOR = "#555555"  # reference (ground-truth DTM), not a map series
assert set(MAP_NAMES) <= set(E1_MAPS)


def load_scans(name: str, n_points: int, n_scans: int | None, max_range: float | None = None):
    """True poses (N, 6) and, per scan, (n_points, 3) body-frame points inside the region
    (and within max_range horizontally of the sensor, if given)."""
    s = dict(np.load(REGIONS_DIR / f"{name}_localization.npz"))
    params = json.loads(str(s["params_json"]))
    mount = Husky(**params["husky"]).mount
    d = load_region(name)
    poses = s["poses_true"].astype(np.float64)
    n = len(poses) if n_scans is None else min(n_scans, len(poses))
    scans = []
    for i in range(n):
        a, b = s["scan_offsets"][i], s["scan_offsets"][i + 1]
        p = s["points_sensor"][a:b].astype(np.float64) + mount
        w = poses[i, :3] + p @ rotation(*poses[i, 3:]).T
        keep = d.region.contains(w[:, 0], w[:, 1])
        if max_range:
            keep &= np.hypot(p[:, 0] - mount[0], p[:, 1] - mount[1]) <= max_range
        p = p[keep]
        rng = np.random.default_rng([SEED, i])
        if len(p) > n_points:
            p = p[rng.choice(len(p), n_points, replace=False)]
        scans.append(p)
    return d, poses[:n], scans


def trials(region_idx: int, n_scans: int, rp_sigma: float = RP_SIGMA):
    """Initial-pose offsets (n_scans, levels, 4), one draw per (region, scan, level), and
    roll/pitch noise (n_scans, 2), one draw per (region, scan); shared by every map."""
    off = np.zeros((n_scans, len(LEVELS), 4))
    rp = np.random.default_rng([SEED, region_idx, 999]).normal(0.0, rp_sigma, (n_scans, 2))
    for i in range(n_scans):
        for k, (dist, yaw_deg) in enumerate(LEVELS):
            rng = np.random.default_rng([SEED, region_idx, i, k])
            th = rng.uniform(-np.pi, np.pi)
            sign = rng.choice([-1.0, 1.0])
            off[i, k] = [dist * np.cos(th), dist * np.sin(th), Z_OFFSET, sign * np.radians(yaw_deg)]
    return off, rp


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def pose4(p6):
    return np.array([p6[0], p6[1], p6[2], p6[5]])


def _trial(pts, rp, init, m, true4):
    t0 = time.perf_counter()
    est, info = register(pts, rp, init, m)
    dt = time.perf_counter() - t0
    est = np.asarray(est, float)
    e = est - true4
    e[3] = wrap(e[3])
    return (
        est,
        {
            "init_offset": (np.asarray(init) - true4).tolist(),
            "estimate": est.tolist(),
            "error": e.tolist(),  # vs. the true pose
            "t_err": float(np.linalg.norm(e[:3])),
            "yaw_err_deg": float(np.degrees(abs(e[3]))),
            "iterations": int(info["iterations"]),
            "cost": float(info["cost"]),
            "converged": bool(info["converged"]),
            "seconds": dt,
        },
    )


def run_map(m, poses, scans, off, rp):
    """Per scan: observability at the true pose, the noise-free floor run, then every
    offset level. Success at level k: within SUCCESS_T / SUCCESS_YAW of the same scan's
    level-0 result (so level 0 succeeds by definition, unless it returns non-finite)."""
    obs, floor0, res = [], [], [[] for _ in LEVELS]
    for i, (p6, pts) in enumerate(zip(poses, scans, strict=True)):
        true4 = pose4(p6)
        t0 = time.perf_counter()
        _, info0 = register(pts, (p6[3], p6[4]), true4.copy(), m)
        t_obs = time.perf_counter() - t0
        w, v = np.linalg.eigh(np.asarray(info0["JtJ"], float))
        vmin = v[:, 0]
        obs.append(
            {
                "lambda": w.tolist(),
                "v_min": vmin.tolist(),
                "rp_noise_deg": np.degrees(rp[i]).tolist(),
                "seconds": t_obs,
                "iterations": int(info0["iterations"]),
            }
        )
        # Accuracy floor without roll/pitch noise: smallest level, true roll and pitch.
        _, t = _trial(pts, (p6[3], p6[4]), true4 + off[i, 0], m, true4)
        floor0.append(t | {"scan": i})
        roll, pitch = p6[3] + rp[i, 0], p6[4] + rp[i, 1]
        ref = None
        for k in range(len(LEVELS)):
            est, t = _trial(pts, (roll, pitch), true4 + off[i, k], m, true4)
            if k == 0:
                ref = est
            dev = est - ref  # vs. this scan's level-0 result
            dev[3] = wrap(dev[3])
            ok = bool(
                np.isfinite(dev).all()
                and np.linalg.norm(dev[:3]) < SUCCESS_T
                and abs(dev[3]) < SUCCESS_YAW
            )
            e = np.array(t["error"])
            res[k].append(
                t
                | {
                    "scan": i,
                    "deviation": dev.tolist(),
                    "success": ok,
                    "dev_along_vmin": float(abs(dev @ vmin)),
                    "err_along_vmin": float(abs(e @ vmin)),
                }
            )
    return {
        "observability": obs,
        "floor": {
            "rp_sigma_0": _floor(floor0) | _timing(floor0),
            "rp_sigma": _floor(res[0]),
            "trials_rp_sigma_0": floor0,
        },
        "levels": [
            {
                "offset_m": dist,
                "offset_yaw_deg": yd,
                "success_rate": float(np.mean([t["success"] for t in r])),
                **_timing(r),
                "trials": r,
            }
            for (dist, yd), r in zip(LEVELS, res, strict=True)
        ],
    }


def _timing(trials):
    """Time and iterations per registration over a set of trials."""
    sec = np.array([t["seconds"] for t in trials])
    it = np.array([t["iterations"] for t in trials])
    return {
        "seconds_total": float(sec.sum()),
        "seconds_median": float(np.median(sec)),
        "seconds_p95": float(np.percentile(sec, 95)),
        "iterations_median": float(np.median(it)),
        "iterations_max": int(it.max()),
    }


def _floor(trials):
    """Median final error (vs. truth) over scans."""
    return {
        "median_t_err": float(np.median([t["t_err"] for t in trials])),
        "median_yaw_err_deg": float(np.median([t["yaw_err_deg"] for t in trials])),
    }


def add_truth_observability(results: dict, meta: dict) -> None:
    """Smallest JtJ eigenvalue at the true pose with the ground-truth Terrain (the DTM's
    bicubic interpolant) as the map: same scans and subsample as the run in `meta`, true
    roll and pitch, started at the true pose. Stored per region as truth_observability."""
    terrain = Terrain.from_geotiff()
    for reg, rr in results.items():
        _, poses, scans = load_scans(reg, meta["points"], rr["n_scans"], meta["max_range"])
        assert [len(p) for p in scans] == rr["points"], f"{reg}: scans differ from the run"
        obs = []
        for p6, pts in zip(poses, scans, strict=True):
            _, info = register(pts, (p6[3], p6[4]), pose4(p6), terrain)
            w, v = np.linalg.eigh(np.asarray(info["JtJ"], float))
            obs.append({"lambda": w.tolist(), "v_min": v[:, 0].tolist()})
        rr["truth_observability"] = obs
    print("median smallest eigenvalue of JtJ at the true pose:")
    for reg, rr in results.items():
        cols = [
            f"{k} {np.median([o['lambda'][0] for o in r['observability']]):6.2f}"
            for k, r in rr["maps"].items()
        ]
        lam_t = np.median([o["lambda"][0] for o in rr["truth_observability"]])
        print(f"  {reg:7s} " + "  ".join(cols) + f"  true terrain {lam_t:6.2f}")


def _stats(trials):
    t = np.array([x["t_err"] for x in trials])
    y = np.array([x["yaw_err_deg"] for x in trials])
    return {
        "t_err_median_m": float(np.median(t)),
        "t_err_p90_m": float(np.percentile(t, 90)),
        "yaw_err_median_deg": float(np.median(y)),
        "yaw_err_p90_deg": float(np.percentile(y, 90)),
        "n": len(trials),
    }


def write_absolute(results: dict) -> None:
    """Final error against the TRUE pose: smallest and largest offset level (roll/pitch
    noise as in the run), and the smallest level without roll/pitch noise (accuracy
    floor, rp sigma 0). Median and 90th percentile; data/processed/e2/absolute.json."""
    table = {}
    hdr = ("region", "map", "case", "t med", "t p90", "yaw med", "yaw p90")
    print("{:7s} {:11s} {:16s} {:>7s} {:>7s} {:>8s} {:>8s}".format(*hdr))
    for reg, rr in results.items():
        table[reg] = {}
        for k, r in rr["maps"].items():
            rows = {
                "floor_rp_sigma_0": _stats(r["floor"]["trials_rp_sigma_0"]),
                "smallest_level": _stats(r["levels"][0]["trials"]),
                "largest_level": _stats(r["levels"][-1]["trials"]),
            }
            table[reg][k] = rows
            for case, st in rows.items():
                print(
                    f"{reg:7s} {k:11s} {case:16s} {100 * st['t_err_median_m']:5.1f}cm "
                    f"{100 * st['t_err_p90_m']:5.1f}cm {st['yaw_err_median_deg']:7.2f}° "
                    f"{st['yaw_err_p90_deg']:7.2f}°"
                )
    OUT.mkdir(parents=True, exist_ok=True)
    note = (
        "final error vs. the true pose. floor_rp_sigma_0: smallest offset level, true roll "
        "and pitch. smallest_level / largest_level: roll/pitch noise as in the run "
        "(results.json meta rp_sigma_deg); smallest_level is the accuracy floor with noise."
    )
    doc = {"note": note, "regions": table}
    (OUT / "absolute.json").write_text(json.dumps(doc, indent=1))
    print(f"wrote {OUT / 'absolute.json'}")


# --- Figures ---------------------------------------------------------------------------


def _style(axes):
    for ax in np.ravel(axes):
        ax.tick_params(labelsize=7, colors=TEXT2)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)


def _runs(results, reg):
    for name in MAP_NAMES:
        for s in SPACINGS:
            r = results[reg]["maps"].get(f"{name}_{s:g}m")
            if r:
                yield name, s, r


FLOOR = 1e-3  # observability figure: lower limit of |e . v_min|
LEVEL_LABELS = [f"{d:g}\n{y:g}°" for d, y in LEVELS]


def plot_registration(results: dict, path: Path) -> None:
    regions = list(results)
    fig, axes = plt.subplots(
        1, len(regions), figsize=(7.0, 2.7), sharey=True, layout="constrained", squeeze=False
    )
    xs = np.arange(len(LEVELS))
    for j, reg in enumerate(regions):
        ax = axes[0, j]
        for name, s, r in _runs(results, reg):
            ls, mk = STYLE[s]
            v = [lv["success_rate"] for lv in r["levels"]]
            ax.plot(
                xs, v, ls=ls, marker=mk, color=COLORS[name], lw=2, ms=4.5, label=f"{name}, {s:g} m"
            )
        ax.set_title(reg, fontsize=9)
        ax.set_xticks(xs, LEVEL_LABELS)
        ax.set_xlabel("initial offset (m, yaw)", fontsize=7)
        ax.set_ylim(-0.03, 1.03)
    axes[0, 0].set_ylabel("success rate", fontsize=8)
    _style(axes)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=7, frameon=False)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def plot_observability(results: dict, path: Path) -> None:
    regions = list(results)
    fig, axes = plt.subplots(2, len(regions), figsize=(7.0, 4.6), layout="constrained")
    axes = np.atleast_2d(axes).reshape(2, len(regions))
    rng = np.random.default_rng(0)  # x jitter only
    for j, reg in enumerate(regions):
        top, bot = axes[0, j], axes[1, j]
        labels = []
        for c, (name, s, r) in enumerate(_runs(results, reg)):
            ls, mk = STYLE[s]
            lam = np.array([o["lambda"][0] for o in r["observability"]])
            top.scatter(
                c + rng.uniform(-0.15, 0.15, lam.size),
                lam,
                s=9,
                marker=mk,
                color=COLORS[name],
                alpha=0.7,
                lw=0,
            )
            top.plot([c - 0.25, c + 0.25], [np.median(lam)] * 2, color="#333333", lw=1.2)
            labels.append(f"{name} {s:g}")
            fails = [t for lv in r["levels"] for t in lv["trials"] if not t["success"]]
            if fails:
                tot = np.array([np.linalg.norm(t["deviation"]) for t in fails])
                along = np.maximum([t["dev_along_vmin"] for t in fails], FLOOR)
                bot.scatter(
                    tot,
                    along,
                    s=10,
                    marker=mk,
                    color=COLORS[name],
                    alpha=0.7,
                    lw=0,
                    label=f"{name}, {s:g} m",
                )
        truth = results[reg].get("truth_observability")
        if truth:
            c = len(labels)
            lam = np.array([o["lambda"][0] for o in truth])
            top.scatter(
                c + rng.uniform(-0.15, 0.15, lam.size),
                lam,
                s=10,
                marker="D",
                color=TRUTH_COLOR,
                alpha=0.7,
                lw=0,
            )
            top.plot([c - 0.25, c + 0.25], [np.median(lam)] * 2, color="#333333", lw=1.2)
            labels.append("true terrain")
        top.set_yscale("log")
        top.set_xticks(range(len(labels)), labels, rotation=35, ha="right", rotation_mode="anchor")
        top.set_title(reg, fontsize=9)
        top.set_xlabel("map, spacing (m)", fontsize=7)
        # log-log: failures span 0.1 m to several m; |e . v| below FLOOR drawn at FLOOR
        bot.set_xscale("log")
        bot.set_yscale("log")
        bot.plot([FLOOR, 10], [FLOOR, 10], color=TEXT2, lw=0.8, ls=":")
        bot.set_xlim(0.05, 10)
        bot.set_ylim(FLOOR, 10)
        bot.set_xlabel("failed trials: |d|", fontsize=7)
        if not bot.has_data():
            bot.text(
                0.5,
                0.5,
                "no failures",
                ha="center",
                fontsize=7,
                color=TEXT2,
                transform=bot.transAxes,
            )
    axes[0, 0].set_ylabel("smallest eigenvalue\nof JᵀJ at true pose", fontsize=8)
    axes[1, 0].set_ylabel("|d · v_min|", fontsize=8)
    _style(axes)
    for ax in axes[0]:
        ax.tick_params(axis="x", labelsize=5.5)
    # Fixed order, whatever runs had failures.
    h = [
        plt.Line2D([], [], ls="", marker=STYLE[sp][1], ms=4, color=COLORS[n], alpha=0.7)
        for n in MAP_NAMES
        for sp in SPACINGS
    ]
    lab = [f"{n}, {sp:g} m" for n in MAP_NAMES for sp in SPACINGS]
    leg = fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=7, frameon=False)
    leg.set_title(
        "d = final pose minus the scan's smallest-level result (x, y, z in m, yaw in rad);"
        " dotted line: all of d along v_min",
        prop={"size": 6.5},
    )
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--points", type=int, default=N_POINTS, help="points per scan (subsample)")
    ap.add_argument("--scans", type=int, default=None, help="first N scans per region")
    ap.add_argument("--regions", nargs="+", default=list(REGION_NAMES))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from results.json")
    ap.add_argument(
        "--post",
        action="store_true",
        help="from results.json: add the true-terrain eigenvalues, write absolute.json, redraw",
    )
    ap.add_argument(
        "--rp-sigma", type=float, default=float(np.degrees(RP_SIGMA)), help="roll/pitch noise, deg"
    )
    ap.add_argument(
        "--max-range",
        type=float,
        default=MAX_RANGE,
        help="drop scan points farther than this horizontally, m (0: no cap)",
    )
    args = ap.parse_args()

    if args.plot_only or args.post:
        doc = json.loads((OUT / "results.json").read_text())
        results = doc["regions"]
        if args.post:
            add_truth_observability(results, doc["meta"])
            (OUT / "results.json").write_text(json.dumps(doc, indent=1))
            write_absolute(results)
        plot_registration(results, FIG / "e2_registration")
        plot_observability(results, FIG / "e2_observability")
        return
    t_start = time.perf_counter()
    results = {}
    for reg in args.regions:
        d, poses, scans = load_scans(reg, args.points, args.scans, args.max_range)
        off, rp = trials(REGION_NAMES.index(reg), len(poses), np.radians(args.rp_sigma))
        results[reg] = {"n_scans": len(poses), "points": [len(p) for p in scans], "maps": {}}
        for spacing in SPACINGS:
            pts = d.subset(spacing)
            for name in MAP_NAMES:
                m, cached = build(name, d, pts, spacing, refit=False)
                t0 = time.perf_counter()
                try:
                    r = run_map(m, poses, scans, off, rp)
                except NotImplementedError:
                    print("register is not implemented yet: nothing to run")
                    return
                r["seconds"] = time.perf_counter() - t0  # whole combination, incl. extra runs
                r["timing"] = _timing([t for lv in r["levels"] for t in lv["trials"]])
                r["map_cached"] = cached
                results[reg]["maps"][f"{name}_{spacing:g}m"] = r
                rates = " ".join(f"{lv['success_rate']:4.0%}" for lv in r["levels"])
                f0, f1 = r["floor"]["rp_sigma_0"], r["floor"]["rp_sigma"]
                print(
                    f"{reg:7s} {name:6s} {spacing:4g} m  success by level: {rates}  "
                    f"floor (median, smallest level) rp 0: {100 * f0['median_t_err']:.1f} cm "
                    f"{f0['median_yaw_err_deg']:.2f} deg, rp {args.rp_sigma:g} deg: "
                    f"{100 * f1['median_t_err']:.1f} cm {f1['median_yaw_err_deg']:.2f} deg  "
                    f"({r['seconds']:.1f} s; per registration median "
                    f"{1e3 * r['timing']['seconds_median']:.0f} ms, "
                    f"{r['timing']['iterations_median']:.0f} iterations)"
                )
    total = time.perf_counter() - t_start
    meta = {
        "levels": LEVELS,
        "z_offset": Z_OFFSET,
        "rp_sigma_deg": args.rp_sigma,
        "max_range": args.max_range,
        "success_t": SUCCESS_T,
        "success_yaw_deg": float(np.degrees(SUCCESS_YAW)),
        "points": args.points,
        "seed": SEED,
        "seconds": total,
    }
    add_truth_observability(results, meta)
    write_absolute(results)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"meta": meta, "regions": results}, indent=1))
    FIG.mkdir(exist_ok=True)
    plot_registration(results, FIG / "e2_registration")
    plot_observability(results, FIG / "e2_observability")
    print(f"total {total:.0f} s; wrote {OUT / 'results.json'}, figures/e2_*.pdf")


if __name__ == "__main__":
    main()
