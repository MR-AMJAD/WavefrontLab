"""Figures of the README, calculated with the installed package.   python docs/figures/readme_figures.py   (needs matplotlib)"""
from pathlib import Path

import numpy as np
from opticalagent_core.zernike import phase_map, unit_disk_grid
from style import DIVERGING, INK, LINE, MUTED, SERIES, figure, glow, plt, save
from wavefrontlab.aberrations import random_aberration
from wavefrontlab.ao import compare
from wavefrontlab.slm import SyntheticSLM, build_lut, calibrate, measure

OUT = Path(__file__).resolve().parents[1] / "images"
ACCENT = "#00a888"
NAMES = {"modal_parabolic": "modal", "spsa": "SPSA"}
SETUP = dict(budget=120, order=3, photons=2000)


def wavefront(coeffs, n=257):
    rho, theta, mask = unit_disk_grid(n)
    return np.where(mask, phase_map(coeffs, rho, theta), np.nan)


def focus(coeffs, n=128, pad=8):
    """Intensity in the focal plane relative to the peak without aberration, centre region (scalar model of the package)."""
    rho, theta, mask = unit_disk_grid(n)
    f = np.zeros((n * pad, n * pad), complex)
    f[:n, :n] = mask * np.exp(1j * phase_map(coeffs, rho, theta))
    i = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2 / mask.sum() ** 2
    m, h = n * pad // 2, 4 * pad
    return i[m - h:m + h + 1, m - h:m + h + 1]


def hero(seed=3):
    ab = random_aberration(1.0, seed)
    r = compare(ab, seed=seed, **SETUP)
    best = r["results"]["modal_parabolic"]
    fix = best["correction"]
    left = {j: ab.get(j, 0.0) - fix.get(j, 0.0) for j in sorted(set(ab) | set(fix))}
    fig = figure(6.1, "Wavefront correction without a wavefront sensor",
                 f"One synthetic aberration of 1 rad RMS, corrected from {best['evaluations']} noisy brightness measurements (modal method)", ACCENT)
    top = fig.add_gridspec(1, 3, left=0.03, right=0.60, top=0.80, bottom=0.47, wspace=0.05)
    limit = float(np.nanmax(np.abs(wavefront(ab))))
    rms = lambda c: float(np.sqrt(sum(v * v for v in c.values())))  # noqa: E731
    for k, (name, c, note) in enumerate((("Aberration", ab, f"{rms(ab):.2f} rad RMS"), ("Correction, modes 4 to 11", fix, f"{rms(fix):.2f} rad RMS"),
                                         ("Residual", left, f"{best['residual_rms_rad']:.2f} rad RMS"))):
        ax = fig.add_subplot(top[k])
        im = ax.imshow(wavefront(c), origin="lower", cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(name, loc="center")
        ax.text(0.5, -0.03, note, transform=ax.transAxes, ha="center", va="top", color=MUTED)
        ax.axis("off")
    bar = fig.colorbar(im, cax=fig.add_axes((0.61, 0.50, 0.010, 0.27)))
    bar.outline.set_visible(False)
    bar.set_label("phase (rad)")
    side = fig.add_gridspec(1, 2, left=0.70, right=0.975, top=0.80, bottom=0.47, wspace=0.08)
    for k, (name, c) in enumerate((("Focus before", ab), ("Focus after", left))):
        i = focus(c)
        ax = fig.add_subplot(side[k])
        ax.imshow(i, origin="lower", cmap=glow(ACCENT), vmin=0, vmax=1, interpolation="bilinear")
        ax.set_title(name, loc="center")
        ax.text(0.5, -0.03, f"peak {i.max():.2f} of ideal", transform=ax.transAxes, ha="center", va="top", color=MUTED)
        ax.set(xticks=[], yticks=[])
    low = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.35, bottom=0.095, wspace=0.17, width_ratios=[1.25, 1])
    ax = fig.add_subplot(low[0])
    j = np.array(sorted(left))
    ax.axvspan(11.5, 15.5, color=LINE, alpha=0.6, lw=0)
    ax.bar(j - 0.2, [ab.get(m, 0) for m in j], 0.36, color=SERIES[1], label="before")
    ax.bar(j + 0.2, [left[m] for m in j], 0.36, color=SERIES[0], label="after")
    ax.axhline(0, color=MUTED, lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))
    ax.text(13.5, ax.get_ylim()[1] - 0.05 * (hi - lo), "outside the corrector", ha="center", va="top", fontsize=9, color=INK)
    ax.set(title="Zernike decomposition", xlabel="mode (Noll index)", ylabel="coefficient (rad RMS)", xticks=j, xlim=(3.5, 15.5))
    ax.legend(ncols=2, loc="upper left", borderaxespad=0.1)
    ax = fig.add_subplot(low[1])
    for (name, res), color in zip(r["results"].items(), SERIES):
        t = [(0, r["initial_metric"])] + list(res["trace"])
        ax.plot(*zip(*t), color=color, label=NAMES[name])
    ax.set(title="Three-photon signal", xlabel="measurements used", ylabel="1 = no aberration", xlim=(0, 120), ylim=(0, 1))
    ax.grid()
    ax.legend(loc="lower right", ncols=2)
    save(fig, OUT / "hero.png")


def methods():
    runs = [compare(random_aberration(1.0, s), seed=s, **SETUP) for s in range(20)]
    runs.sort(key=lambda r: r["initial_metric"])
    fig = figure(3.9, "Repeatability and modulator calibration",
                 "Left: 20 synthetic aberrations of 1 rad RMS, 120 measurements each. Right: synthetic 8-bit phase modulator", ACCENT)
    grid = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.73, bottom=0.14, wspace=0.17, width_ratios=[1.25, 1])
    ax, x = fig.add_subplot(grid[0]), np.arange(1, 21)
    first = [r["initial_metric"] for r in runs]
    ax.vlines(x, first, [max(v["final_metric"] for v in r["results"].values()) for r in runs], color=LINE, lw=1.5)
    ax.plot(x, first, "o", color=MUTED, ms=6, label="before")
    for (name, label), color, mark in zip(NAMES.items(), SERIES, "os"):
        ax.plot(x, [r["results"][name]["final_metric"] for r in runs], mark, color=color, ms=6.5, mec="#16222c", label=label)
    ax.set(title="Three-photon signal before and after", xlabel="aberration, sorted by the signal before correction", ylabel="1 = no aberration",
           ylim=(0, 1.22), xticks=[1, 5, 10, 15, 20], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y")
    ax.legend(ncols=3, loc="upper left")
    ax, s = fig.add_subplot(grid[1]), SyntheticSLM()
    m, cal = measure(s, 0.01, 0), calibrate()
    for phase, color, label, key in ((np.linspace(0, s.stroke_rad, s.levels), SERIES[1], "linear response assumed", "uncalibrated_linear"),
                                     (m["phase_measured"], SERIES[0], "calibrated", "calibrated")):
        lut = build_lut(m["gray"], phase)
        ax.plot(lut["target_rad"], s.response(lut["gray"]) - s.response(0) - lut["target_rad"], color=color,
                label=f"{label}, {cal[key]['rms_error_rad']:.3f} rad RMS")
    ax.set(title="Phase error of the modulator", xlabel="requested phase (rad)", ylabel="error (rad)", xlim=(0, 2 * np.pi))
    ax.set_ylim(top=0.55)
    ax.grid()
    ax.legend(loc="upper left")
    save(fig, OUT / "methods.png")


if __name__ == "__main__":
    hero()
    methods()
