"""Spinning-LiDAR presets and beam directions in the sensor frame.

Sensor frame: x forward, y left, z up (same axes as the body). Azimuth is measured
counter-clockwise from +x, elevation up from the xy-plane. A scan is a
(n_beams, n_azimuth) grid of rays.

Sources:
- OS1-32 Rev 7: Ouster OS1 datasheet, hardware Rev 7
  (https://data.ouster.io/downloads/datasheets/datasheet-rev7-v3p1-os1.pdf):
  vertical FOV +21.2 to -21.2 deg; 32 channels; 512/1024/2048 per revolution at
  10 or 20 Hz; 90 m at 10% reflectivity; range precision 0.5-3 cm (1 sigma).
  Beam layout (uniform vs gradient) not given; uniform spacing is assumed.
- VLP-16: Velodyne Puck datasheet 63-9229 Rev K: +15 to -15 deg at 2.0 deg,
  16 channels, 0.1-0.4 deg azimuth at 5-20 Hz (0.2 deg at 10 Hz), 100 m,
  range accuracy up to +/-3 cm typical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LidarSpec:
    name: str
    elevations_deg: tuple[float, ...]  # one per beam, top beam first
    n_azimuth: int  # columns per revolution
    max_range: float  # m
    range_sigma: float  # Gaussian range noise, m

    @property
    def n_beams(self) -> int:
        return len(self.elevations_deg)

    def angles(self, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(elevation (n_beams,), azimuth (n_azimuth,)) in radians.

        phase: azimuth of column 0 (the spin phase at the start of the scan).
        """
        el = np.radians(np.asarray(self.elevations_deg))
        az = phase + 2 * np.pi * np.arange(self.n_azimuth) / self.n_azimuth
        return el, az

    def directions(self, phase: float = 0.0) -> np.ndarray:
        """Unit beam directions in the sensor frame, shape (n_beams, n_azimuth, 3)."""
        el, az = self.angles(phase)
        el, az = el[:, None], az[None, :]
        return np.stack(
            np.broadcast_arrays(np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)),
            axis=-1,
        )


OS1_32 = LidarSpec(
    name="OS1-32",
    elevations_deg=tuple(np.linspace(21.2, -21.2, 32)),
    n_azimuth=1024,
    max_range=90.0,
    range_sigma=0.03,
)

VLP_16 = LidarSpec(
    name="VLP-16",
    elevations_deg=tuple(np.arange(15.0, -15.1, -2.0)),
    n_azimuth=1800,
    max_range=100.0,
    range_sigma=0.03,
)

PRESETS = {s.name: s for s in (OS1_32, VLP_16)}
