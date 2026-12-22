"""Animation for docs/DEMONSTRATION.md, calculated with the installed package.   python docs/figures/animation.py   (needs matplotlib)

The modal correction of the README figure, mode by mode.  Each frame is a run that is stopped after 3, 6, 9, ... measurements; the noise
of a run depends only on its seed, so the shorter runs are the beginnings of the longest one (checked below).
"""
import numpy as np
from readme_figures import ACCENT, OUT, SETUP, focus, wavefront
from style import DIVERGING, INK, LINE, MUTED, SERIES, animate, figure, glow, pixels
from wavefrontlab.aberrations import random_aberration
from wavefrontlab.ao import SyntheticMicroscope, modal_parabolic

SEED, STEPS = 3, SETUP["budget"] // 3


def stopped(ab, measurements):
    scope = SyntheticMicroscope(dict(ab), order=SETUP["order"], photons=SETUP["photons"], seed=SEED, budget=measurements)
    return modal_parabolic(scope, passes=5)


def frame(ab, runs, k, limit):
    fix = runs[k]["correction"] if k else {}
    left = {j: ab.get(j, 0.0) - fix.get(j, 0.0) for j in sorted(set(ab) | set(runs[-1]["correction"]))}
    rms = float(np.sqrt(sum(v * v for v in left.values())))
    fig = figure(5.6, "Correcting a wavefront from image brightness alone",
                 "Modal method, three noisy measurements for each mode, one synthetic aberration of 1 rad RMS", ACCENT)
    top = fig.add_gridspec(1, 3, left=0.03, right=0.975, top=0.79, bottom=0.44, wspace=0.12, width_ratios=[1, 1, 1.5])
    ax = fig.add_subplot(top[0])
    ax.imshow(wavefront(left), origin="lower", cmap=DIVERGING, vmin=-limit, vmax=limit)
    ax.set_title("Remaining phase", loc="center")
    ax.text(0.5, -0.03, f"{rms:.2f} rad RMS", transform=ax.transAxes, ha="center", va="top", color=MUTED)
    ax.axis("off")
    ax, i = fig.add_subplot(top[1]), focus(left)
    ax.imshow(i, origin="lower", cmap=glow(ACCENT), vmin=0, vmax=1, interpolation="bilinear")
    ax.set_title("Focus", loc="center")
    ax.text(0.5, -0.03, f"peak {i.max():.2f} of ideal", transform=ax.transAxes, ha="center", va="top", color=MUTED)
    ax.set(xticks=[], yticks=[])
    ax = fig.add_subplot(top[2])
    ax.axis("off")
    now = "before correction" if not k else f"pass {(k - 1) // 8 + 1}, mode {4 + (k - 1) % 8} adjusted"
    ax.text(0.12, 0.86, f"{3 * k} of {3 * STEPS} measurements", fontsize=13, fontweight="bold", va="top")
    ax.text(0.12, 0.66, now, color=MUTED, va="top")
    ax.text(0.12, 0.44, f"signal {runs[k]['final_metric']:.2f}", fontsize=13, fontweight="bold", va="top")
    ax.text(0.12, 0.24, "1 = no aberration", color=MUTED, va="top")
    low = fig.add_gridspec(1, 2, left=0.065, right=0.975, top=0.32, bottom=0.105, wspace=0.17, width_ratios=[1.25, 1])
    ax, j = fig.add_subplot(low[0]), np.array(sorted(left))
    ax.axvspan(11.5, 15.5, color=LINE, alpha=0.6, lw=0)
    ax.bar(j, [left[m] for m in j], 0.6, color=[INK if k and m == 4 + (k - 1) % 8 else SERIES[0] for m in j])
    ax.axhline(0, color=MUTED, lw=0.8)
    span = 1.15 * max(abs(v) for v in ab.values())
    ax.set(title="Remaining Zernike coefficients", xlabel="mode (Noll index)", ylabel="rad RMS", xticks=j, xlim=(3.5, 15.5), ylim=(-span, span))
    ax.text(13.5, 0.95 * span, "outside the corrector", ha="center", va="top", fontsize=9)
    ax = fig.add_subplot(low[1])
    y = [r["final_metric"] for r in runs]
    ax.plot([3 * n for n in range(k + 1)], y[:k + 1], color=SERIES[0])
    ax.plot(3 * k, y[k], "o", color=INK, ms=6)
    ax.set(title="Three-photon signal", xlabel="measurements used", xlim=(0, 3 * STEPS), ylim=(0, 1))
    ax.grid()
    return pixels(fig)


if __name__ == "__main__":
    ab = random_aberration(1.0, SEED)
    runs = [stopped(ab, 3 * k) for k in range(STEPS + 1)]
    if any(abs(r["final_metric"] - t[1]) > 1e-12 for r, t in zip(runs[1:], runs[-1]["trace"])):
        raise SystemExit("a shorter run is not the beginning of the longest one")
    limit = float(np.nanmax(np.abs(wavefront(ab))))
    print("signal", " ".join(f"{r['final_metric']:.2f}" for r in runs[::8]), "| residual", f"{runs[-1]['residual_rms_rad']:.2f} rad RMS")
    shown = [*range(17), *range(20, STEPS + 1, 4)]          # every step of the first two passes, then every fourth
    animate([frame(ab, runs, k, limit) for k in shown], [1.8] + [0.45] * (len(shown) - 2) + [2.5], OUT / "correction_steps.png", colors=None)
