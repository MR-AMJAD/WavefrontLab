"""Illustrated report: one synthetic aberration corrected by two methods with the same number of measurements."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from opticalagent_core.figure import DIVERGING, Figure, to_svg
from opticalagent_core.report import Svg, render
from opticalagent_core.zernike import phase_map, unit_disk_grid

from . import __version__
from .aberrations import random_aberration
from .ao import compare
from .slm import calibrate

SETUP = {"aberration_rms_rad": 1.0, "budget": 120, "order": 3, "photons": 2000, "seed": 3}


def wavefront_figure(title: str, coeffs: dict, limit: float) -> Svg:
    rho, theta, mask = unit_disk_grid(65)
    z = phase_map(coeffs, rho, theta)
    cells = [[float(v) if m else None for v, m in zip(zr, mr)] for zr, mr in zip(z, mask)]
    return Svg(to_svg(Figure(title, "pupil x", "pupil y", equal=True, height=300.0,
                             image={"z": cells, "x0": -1.0, "x1": 1.0, "y0": -1.0, "y1": 1.0, "lo": -limit,
                                    "hi": limit, "stops": DIVERGING, "label": "rad"})))


def demo(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ab = random_aberration(SETUP["aberration_rms_rad"], SETUP["seed"])
    r = compare(ab, SETUP["budget"], SETUP["order"], SETUP["photons"], SETUP["seed"])
    rho, theta, mask = unit_disk_grid(65)
    limit = float(np.max(np.abs(phase_map(ab, rho, theta)[mask])))
    sections = [("Setup (synthetic)", SETUP), ("Aberration", wavefront_figure("Before correction", ab, limit))]
    for name, res in r["results"].items():
        left = {j: ab.get(j, 0.0) - res["correction"].get(j, 0.0) for j in set(ab) | set(res["correction"])}
        sections.append((f"After {name}", wavefront_figure(f"Residual, {name}", left, limit)))
        sections.append((f"Result of {name}", {"measurements": res["evaluations"], "metric": res["final_metric"],
                                               "residual_rms_rad": res["residual_rms_rad"]}))
    series = [{"name": n, "x": [0] + [t[0] for t in v["trace"]],
               "y": [r["initial_metric"]] + [t[1] for t in v["trace"]]} for n, v in r["results"].items()]
    sections.append(("Convergence", Svg(to_svg(Figure("Noise-free metric against measurements used", "measurements",
                                                      "metric (1 = no aberration)", series=series)))))
    s = calibrate()
    sections.append(("Synthetic modulator calibration", {k: s[k] for k in ("calibrated", "uncalibrated_linear")}))
    path = out_dir / "REPORT.html"
    path.write_text(render("WavefrontLab demonstration", sections,
                           assumptions=["Synthetic aberration, detector noise and modulator; no measured data.",
                                        "One seed: this is an illustration, not a ranking of the methods."],
                           validity=["scalar focus model", "correction in the same Zernike basis as the aberration"],
                           reproducibility={"command": "python -m wavefrontlab demo", "package_version": __version__}),
                    encoding="utf-8", newline="\n")
    return path
