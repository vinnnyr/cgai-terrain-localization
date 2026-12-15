"""Frames: sensor -> body -> world.

World: x = easting, y = northing, z = up (ENU, the DTM's frame).
Body:  x forward, y left, z up (ROS REP-103), origin on the wheel-contact plane
       below the centre of the robot (base_footprint).
Sensor: axes parallel to the body, origin at `mount` in the body frame.

A pose is (x, y, z, roll, pitch, yaw) of the body in the world, angles in radians.
R = Rz(yaw) Ry(pitch) Rx(roll) maps body vectors to world vectors, so
    p_world = p_body_origin + R @ (mount + range * d_sensor).
Positive pitch tips the nose down; positive roll lifts the left side.
"""

from __future__ import annotations

import numpy as np


def rotation(roll, pitch, yaw) -> np.ndarray:
    """Rz(yaw) Ry(pitch) Rx(roll); inputs broadcast, output shape (..., 3, 3)."""
    roll, pitch, yaw = np.broadcast_arrays(
        *(np.asarray(a, dtype=float) for a in (roll, pitch, yaw))
    )
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.stack(
        [
            np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], axis=-1),
            np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], axis=-1),
            np.stack([-sp, cp * sr, cp * cr], axis=-1),
        ],
        axis=-2,
    )


def sensor_rays(
    pose: np.ndarray, mount: np.ndarray, dirs_sensor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """World ray origin (3,) and unit directions (..., 3) for one body pose.

    pose: (6,) body pose. mount: (3,) sensor origin in the body frame.
    dirs_sensor: (..., 3) beam directions in the sensor frame.
    """
    R = rotation(*pose[3:])
    origin = pose[:3] + R @ mount
    return origin, dirs_sensor @ R.T
