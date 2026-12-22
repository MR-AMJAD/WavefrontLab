"""Generic synthetic phase-only SLM calibration (simulation; no device data).

Synthetic device: phase response phi(g) = stroke * (g / g_max)^gamma + ripple * sin(2 pi g / ripple_period), with g the
grey level (0 .. 2^bits - 1).  Synthetic measurement: four-step phase-shifting interferometry per grey level,
I_k = A + B cos(phi(g) + k pi / 2) + noise, phase = atan2(I_4 - I_2, I_1 - I_3) (sign per convention below), unwrapped
along g.  Calibration: monotone inverse LUT target phase -> grey level by nearest measured response.
Reference: J. Schwider et al., Appl. Opt. 22, 3421 (1983) (phase shifting);
Z. Zhang, G. Lu and F. T. S. Yu, Opt. Eng. 33, 3018 (1994) (phase measurement of liquid-crystal modulators).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticSLM:
    bits: int = 8
    stroke_rad: float = 2.3 * math.pi
    gamma: float = 1.25
    ripple_rad: float = 0.05
    ripple_period: float = 37.0

    @property
    def levels(self) -> int:
        return 2 ** self.bits

    def response(self, g) -> np.ndarray:
        g = np.asarray(g, float)
        u = g / (self.levels - 1)
        return self.stroke_rad * u ** self.gamma + self.ripple_rad * np.sin(2 * math.pi * g / self.ripple_period)


def measure(slm: SyntheticSLM, noise: float = 0.01, seed: int = 0, A: float = 1.0, B: float = 0.8) -> dict:
    rng = np.random.default_rng(seed)
    g = np.arange(slm.levels)
    phi = slm.response(g)
    I = [A + B * np.cos(phi + k * math.pi / 2) + noise * rng.standard_normal(g.size) for k in range(4)]
    wrapped = np.arctan2(I[3] - I[1], I[0] - I[2])
    meas = np.unwrap(wrapped)
    meas = meas - meas[0]
    return {"gray": g, "phase_true": phi - phi[0], "phase_measured": meas}


def build_lut(gray, phase, target_range_rad: float = 2 * math.pi, n_out: int | None = None) -> dict:
    """Inverse LUT on a uniform target-phase grid in [0, target_range); reports reachability and linearity."""
    gray = np.asarray(gray)
    phase = np.maximum.accumulate(np.asarray(phase, float))      # enforce monotonic response for inversion
    n_out = n_out or gray.size
    targets = np.linspace(0, target_range_rad, n_out, endpoint=False)
    if phase[-1] < targets[-1]:
        reachable = False
    else:
        reachable = True
    idx = np.searchsorted(phase, targets)
    idx = np.clip(idx, 1, gray.size - 1)
    pick = np.where(np.abs(phase[idx] - targets) < np.abs(phase[idx - 1] - targets), idx, idx - 1)
    return {"target_rad": targets, "gray": gray[pick], "reachable": reachable, "stroke_measured_rad": float(phase[-1])}


def evaluate_lut(slm: SyntheticSLM, lut: dict) -> dict:
    achieved = slm.response(lut["gray"]) - slm.response(0)
    err = achieved - lut["target_rad"]
    return {"rms_error_rad": float(np.sqrt(np.mean(err ** 2))), "max_abs_error_rad": float(np.max(np.abs(err))),
            "rms_error_waves": float(np.sqrt(np.mean(err ** 2)) / (2 * math.pi)),
            "quantisation_limit_rad": float(slm.stroke_rad / slm.levels / math.sqrt(12))}


def calibrate(slm: SyntheticSLM | None = None, noise: float = 0.01, seed: int = 0) -> dict:
    slm = slm or SyntheticSLM()
    m = measure(slm, noise, seed)
    lut = build_lut(m["gray"], m["phase_measured"])
    ev = evaluate_lut(slm, lut)
    linear = build_lut(m["gray"], np.linspace(0, slm.stroke_rad, slm.levels))   # naive linear assumption
    ev_lin = evaluate_lut(slm, linear)
    return {"device": asdict(slm), "noise": noise, "seed": seed, "reachable_2pi": lut["reachable"],
            "stroke_measured_rad": lut["stroke_measured_rad"], "calibrated": ev, "uncalibrated_linear": ev_lin,
            "lut_gray": lut["gray"].tolist()}
