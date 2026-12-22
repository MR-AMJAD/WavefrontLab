"""Typed engines of this package (inputs with units and defaults, plain-data outputs)."""
from __future__ import annotations

from opticalagent_core.registry import EngineSpec, optional

from .aberrations import random_aberration
from .ao import compare
from .slm import SyntheticSLM, calibrate


def run_ao(x: dict) -> dict:
    ab = random_aberration(x["aberration_rms_rad"], x["seed"])
    r = compare(ab, x["budget"], x["order"], x.get("photons"), x["seed"])
    r["aberration"] = ab
    for v in r["results"].values():
        v["trace"] = v["trace"][-5:]
    return r


ADAPTIVE_OPTICS = EngineSpec("adaptive_optics", "Sensorless AO comparison (modal parabolic, SPSA)", run_ao,
            {"aberration_rms_rad": optional("rad", 1.0), "budget": optional("", 96), "order": optional("", 2),
             "photons": optional("", None), "seed": optional("", 0)},
            ("final metric", "residual RMS"), ("scalar FFT focus", "synthetic aberrations"), ("numpy",), "s")

def run_slm(x: dict) -> dict:
    r = calibrate(SyntheticSLM(bits=x["bits"], gamma=x["gamma"]), noise=x["noise"], seed=x["seed"])
    r.pop("lut_gray")
    return r


SLM_CALIBRATION = EngineSpec("slm_calibration", "Synthetic phase-only SLM calibration", run_slm,
            {"bits": optional("", 8), "gamma": optional("", 1.25), "noise": optional("", 0.01), "seed": optional("", 0)},
            ("LUT error",), ("synthetic device and measurement",), ("numpy",))


ENGINES = (ADAPTIVE_OPTICS, SLM_CALIBRATION)
