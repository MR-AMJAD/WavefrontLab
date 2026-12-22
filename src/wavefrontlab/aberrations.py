"""Synthetic optical aberrations for simulation studies (no measured data).

Random aberrations: Zernike modes 5..jmax with variance falling as (n + 1)^-p (a generic smoothness prior; p = 11/3
mimics Kolmogorov-like falloff), scaled to a requested total RMS in radians.  Deterministic for a given seed.
"""
from __future__ import annotations

import math

import numpy as np

from opticalagent_core.zernike import noll_to_nm, rms


def random_aberration(rms_rad: float, seed: int, modes=range(5, 16), falloff: float = 11 / 3) -> dict:
    rng = np.random.default_rng(seed)
    modes = list(modes)
    w = np.array([(noll_to_nm(j)[0] + 1) ** (-falloff / 2) for j in modes])
    c = rng.standard_normal(len(modes)) * w
    c *= rms_rad / math.sqrt(float(np.sum(c * c)))
    return {j: float(v) for j, v in zip(modes, c)}


def named(**kw) -> dict:
    """Build coefficients from names: defocus, astig, astig45, coma_x, coma_y, trefoil, spherical (radians RMS)."""
    keys = {"astig45": 5, "defocus": 4, "astig": 6, "coma_y": 7, "coma_x": 8, "trefoil_y": 9, "trefoil": 10,
            "spherical": 11}
    out = {}
    for k, v in kw.items():
        if k not in keys:
            raise KeyError(f"unknown aberration {k!r}; known: {sorted(keys)}")
        out[keys[k]] = float(v)
    return out


def marechal_strehl(coeffs: dict) -> float:
    """Extended Marechal approximation exp(-sigma^2) (sigma = RMS phase in radians, piston/tilt excluded)."""
    return math.exp(-rms(coeffs, exclude=(1, 2, 3)) ** 2)
