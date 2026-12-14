"""E2: scan-to-map registration (residual and pose optimizer written by me).

Estimate the body pose (x, y, z, yaw) of one localization scan against a height map,
with roll and pitch given by the IMU. Residual per point:
    r_i = z_w,i - h_map(x_w,i, y_w,i),   p_w,i = t + R(roll, pitch, yaw) @ p_i
minimized by scipy's least_squares (trust-region reflective) with the analytic Jacobian,
which uses the map's gradient (terrain_map.gradient).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from terrain_localization.frames import rotation
from terrain_localization.maps import HeightMap


def register(
    points_sensor: np.ndarray,
    roll_pitch: tuple[float, float],
    init_pose: np.ndarray,
    terrain_map: HeightMap,
) -> tuple[np.ndarray, dict]:
    """Register one scan to a height map.

    points_sensor: (N, 3) scan points with the sensor mount offset already added,
        i.e. in the body frame (the sensor axes are parallel to the body's, so this
        is a translation). Then p_world = t + R(roll, pitch, yaw) @ p, the same
        convention as maps.scan_to_world.
    roll_pitch: (roll, pitch) in radians, from the IMU (held fixed).
    init_pose: (4,) initial (x, y, z, yaw), UTM metres and radians.
    terrain_map: anything with height(x, y) and gradient(x, y) -> (dh/dx, dh/dy) in
        world units (GridMap, NeuralHeightField). GridMap returns NaN outside its
        extent (region + 2 m); the neural field extrapolates there.

    Returns (pose, info):
        pose: (4,) estimated (x, y, z, yaw).
        info: dict with
            "iterations": int, solver iterations (Jacobian evaluations, res.njev)
            "cost":       float, final mean squared residual over the points that land
                          inside the map (m^2)
            "converged":  bool
            "JtJ":        (4, 4) J^T J at the final pose, columns ordered (x, y, z, yaw),
                          yaw in radians
    """
    p = np.asarray(points_sensor, dtype=np.float64)
    init = np.asarray(init_pose, dtype=np.float64)
    roll, pitch = roll_pitch
    q = rotation(roll, pitch, 0.0)  # Ry(pitch) Rx(roll); R = Rz(yaw) @ q

    def world(theta):
        yaw = theta[3]
        c, s = np.cos(yaw), np.sin(yaw)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        drz = np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])
        return theta[:3] + p @ (rz @ q).T, p @ (drz @ q).T  # points, d points / d yaw

    # Optimise the offset from init_pose: UTM coordinates (~1e6 m) would make the
    # solver's relative tolerances on x far too loose.
    def residual(delta):
        pw, _ = world(init + delta)
        r = pw[:, 2] - terrain_map.height(pw[:, 0], pw[:, 1])
        # Points outside a finite map (NaN) are dropped from the cost.
        return np.where(np.isfinite(r), r, 0.0)

    def jacobian(delta):
        pw, dp = world(init + delta)
        hx, hy = terrain_map.gradient(pw[:, 0], pw[:, 1])
        valid = np.isfinite(terrain_map.height(pw[:, 0], pw[:, 1]))
        hx, hy = np.where(valid, hx, 0.0), np.where(valid, hy, 0.0)
        jac = np.column_stack(
            [-hx, -hy, valid.astype(float), dp[:, 2] - hx * dp[:, 0] - hy * dp[:, 1]]
        )
        return jac * valid[:, None]

    res = least_squares(
        residual,
        np.zeros(4),
        jac=jacobian,
        method="trf",
        x_scale="jac",
        xtol=1e-10,
        ftol=1e-12,
        gtol=1e-10,
        max_nfev=500,
    )
    pose = init + res.x
    jac = jacobian(res.x)
    n_valid = max(int(np.count_nonzero(jac[:, 2])), 1)
    info = {
        "iterations": int(res.njev),
        "cost": float(2.0 * res.cost / n_valid),
        "converged": bool(res.success),
        "JtJ": jac.T @ jac,
    }
    return pose, info
