"""Clearpath Husky resting on the terrain: wheel contacts -> body pose.

Dimensions (Husky A200):
- 990 x 670 x 390 mm (L x W x H), ground clearance 130 mm: Clearpath spec
  comparison, https://clearpathrobotics.com/husky-spec-comparison/
- wheelbase 0.512 m, track 0.555 m, wheel radius 0.1651 m: these are not in
  Clearpath's spec tables; taken from the official URDF,
  https://github.com/husky/husky/blob/noetic-devel/husky_description/urdf/husky.urdf.xacro
  (properties `wheelbase`, `track`, `wheel_radius`).

Model: each wheel touches the ground directly below its hub, at height
h(x_wheel, y_wheel). A least-squares plane through the four contacts gives the
body's roll and pitch; the body origin is that plane's point below the robot's
centre. (A real wheel touches a slope slightly uphill of its hub; with a 0.17 m
radius on <= 12 deg slopes the shift is <= 3.5 cm, ignored.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from terrain_localization.raymarch import HeightFn


@dataclass(frozen=True)
class Husky:
    wheelbase: float = 0.512  # m, front-rear axle distance (URDF)
    track: float = 0.555  # m, left-right wheel centre distance (URDF)
    wheel_radius: float = 0.1651  # m (URDF)
    length: float = 0.990  # m (spec page)
    width: float = 0.670  # m (spec page)
    height: float = 0.390  # m (spec page)
    mount_height: float = 0.70  # sensor origin above the contact plane, m (our choice)
    mount_x: float = 0.0  # sensor forward offset in the body frame, m (our choice)
    mount_y: float = 0.0  # sensor left offset in the body frame, m (our choice)

    @property
    def mount(self) -> np.ndarray:
        return np.array([self.mount_x, self.mount_y, self.mount_height])

    def wheels(self) -> np.ndarray:
        """(4, 2) wheel (forward, left) positions in the body frame: FL, FR, RL, RR."""
        a, b = self.wheelbase / 2, self.track / 2
        return np.array([[a, b], [a, -b], [-a, b], [-a, -b]])


def rest_on_terrain(
    height: HeightFn, x: np.ndarray, y: np.ndarray, yaw: np.ndarray, robot: Husky
) -> np.ndarray:
    """Body poses (N, 6) = (x, y, z, roll, pitch, yaw) for robots at (x, y, yaw).

    Fits z = z0 + s_f * forward + s_l * left through the four wheel contacts
    (least squares, in the yaw-aligned frame), then
      pitch = -atan(s_f)                       (nose down is positive pitch)
      roll  = atan2(s_l, sqrt(1 + s_f^2))
    which makes the body z-axis the plane normal (-s_f, -s_l, 1)/norm (see
    tests/test_husky.py). NaN pose if any contact height is unknown.
    """
    x, y, yaw = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, y, yaw))
    w = robot.wheels()  # (4, 2)
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    wx = x[:, None] + c * w[:, 0] - s * w[:, 1]  # (N, 4)
    wy = y[:, None] + s * w[:, 0] + c * w[:, 1]
    hz = height(wx, wy)  # (N, 4) contact heights
    # Same design matrix for every robot: columns 1, forward, left.
    A = np.column_stack([np.ones(4), w])
    coef = np.linalg.pinv(A) @ hz.T  # (3, N): z0, s_f, s_l
    z0, s_f, s_l = coef
    pitch = -np.arctan(s_f)
    roll = np.arctan2(s_l, np.hypot(1.0, s_f))
    return np.column_stack([x, y, z0, roll, pitch, yaw])
