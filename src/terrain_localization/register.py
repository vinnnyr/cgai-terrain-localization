"""E2: scan-to-map registration (residual and pose optimizer written by me).

Estimate the body pose (x, y, z, yaw) of one localization scan against a height map,
with roll and pitch given by the IMU. Residual per point:
    r_i = z_w,i - h_map(x_w,i, y_w,i),   p_w,i = t + R(roll, pitch, yaw) @ p_i
minimized by Gauss-Newton with the map's analytic gradient (terrain_map.gradient).
"""

from __future__ import annotations

import numpy as np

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
            "iterations": int, Gauss-Newton iterations taken
            "cost":       float, final cost
            "converged":  bool
            "JtJ":        (4, 4) J^T J at the final pose, columns ordered (x, y, z, yaw),
                          yaw in radians
    """
    raise NotImplementedError("register: the residual and optimizer are mine to write")
