"""Generic sensorless adaptive optics on a synthetic microscope (simulation only).

Model: scalar Fourier-optics focus of a circular pupil (FFT, zero padded), aberration phase from Zernike coefficients,
correction applied by a modal corrector with the same basis.  Image metric for n-photon excitation:
M = sum(I^n) / sum(I_0^n) with I_0 the diffraction-limited PSF (M = 1 at perfect correction).  Optional shot noise:
the measured metric is Poisson(photons * M) / photons.

Algorithms (all with a hard evaluation budget):
* ``modal_parabolic``: sequential modal correction; for each mode three measurements at c - b, c, c + b and the vertex
  of the fitted parabola in log(metric) (Booth et al., PNAS 99, 5788 (2002); D. Debarre et al., Opt. Lett. 34, 2495 (2009)).
* ``spsa``: simultaneous perturbation stochastic approximation (J. C. Spall, IEEE TAC 37, 332 (1992)) with the
  standard gain sequences a_k = a / (k + 1 + A)^alpha, c_k = c / (k + 1)^gamma.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from opticalagent_core.zernike import phase_map, unit_disk_grid


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class SyntheticMicroscope:
    aberration: dict
    modes: tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10, 11)
    order: int = 2
    n_pupil: int = 64
    pad: int = 2
    photons: float | None = None
    seed: int = 0
    budget: int = 10 ** 9
    evaluations: int = 0
    history: list = field(default_factory=list)

    def __post_init__(self):
        self._rho, self._th, self._mask = unit_disk_grid(self.n_pupil)
        self._basis = {j: phase_map({j: 1.0}, self._rho, self._th) for j in set(self.modes) | set(self.aberration)}
        self._ab = sum((c * self._basis[j] for j, c in self.aberration.items()), np.zeros_like(self._rho))
        self._rng = np.random.default_rng(self.seed)
        self._ref = self._raw(np.zeros_like(self._rho))

    def _raw(self, phase) -> float:
        n = self.n_pupil * self.pad
        f = np.zeros((n, n), complex)
        f[:self.n_pupil, :self.n_pupil] = self._mask * np.exp(1j * phase)
        I = np.abs(np.fft.fft2(f)) ** 2
        I /= self._mask.sum() ** 2
        return float(np.sum(I ** self.order))

    def _corr(self, c) -> np.ndarray:
        return sum((float(v) * self._basis[j] for j, v in zip(self.modes, c)), np.zeros_like(self._rho))

    def true_metric(self, c) -> float:
        return self._raw(self._ab - self._corr(c)) / self._ref

    def measure(self, c) -> float:
        if self.evaluations >= self.budget:
            raise BudgetExceeded(f"evaluation budget {self.budget} exhausted")
        self.evaluations += 1
        m = self.true_metric(c)
        if self.photons:
            m = self._rng.poisson(self.photons * m) / self.photons
        self.history.append(m)
        return m

    def residual_rms(self, c) -> float:
        res = self._ab - self._corr(c)
        r = res[self._mask] - res[self._mask].mean()
        return float(np.sqrt(np.mean(r * r)))


def modal_parabolic(scope: SyntheticMicroscope, bias_rad: float = 0.8, passes: int = 2, bound_rad: float = 3.0,
                    shrink: float = 0.6) -> dict:
    c = np.zeros(len(scope.modes))
    trace = []
    b = bias_rad
    try:
        for _ in range(passes):
            for i in range(len(c)):
                vals = []
                for s in (-b, 0.0, b):
                    t = c.copy()
                    t[i] += s
                    vals.append(scope.measure(t))
                # Gaussian (log-parabola) fit: exact for a metric exp(-a (x - x0)^2), robust far from the optimum
                m_minus, m0, m_plus = (math.log(max(v, 1e-12)) for v in vals)
                den = m_plus + m_minus - 2 * m0
                if den < 0:
                    step = b * (m_minus - m_plus) / (2 * den)
                    c[i] = float(np.clip(c[i] + np.clip(step, -2 * b, 2 * b), -bound_rad, bound_rad))
                else:
                    c[i] += b if m_plus > m_minus else (-b if m_minus > m_plus else 0.0)
                trace.append((scope.evaluations, scope.true_metric(c)))
            b *= shrink
    except BudgetExceeded:
        pass
    return {"algorithm": "modal_parabolic", "correction": dict(zip(scope.modes, c.tolist())),
            "final_metric": scope.true_metric(c), "evaluations": scope.evaluations, "trace": trace,
            "residual_rms_rad": scope.residual_rms(c)}


def spsa(scope: SyntheticMicroscope, iterations: int = 200, a: float = 0.6, c0: float = 0.4, A: float = 10.0,
         alpha: float = 0.602, gamma: float = 0.101, bound_rad: float = 3.0, seed: int = 1) -> dict:
    rng = np.random.default_rng(seed)
    x = np.zeros(len(scope.modes))
    trace = []
    try:
        for k in range(iterations):
            ak = a / (k + 1 + A) ** alpha
            ck = c0 / (k + 1) ** gamma
            delta = rng.choice([-1.0, 1.0], size=x.size)
            yp = scope.measure(x + ck * delta)
            ym = scope.measure(x - ck * delta)
            scale = max(abs(yp) + abs(ym), 1e-12) / 2.0      # normalised gradient (metric-scale invariant)
            ghat = (yp - ym) / (2 * ck * delta) / scale
            x = np.clip(x + ak * ghat, -bound_rad, bound_rad)
            trace.append((scope.evaluations, scope.true_metric(x)))
    except BudgetExceeded:
        pass
    return {"algorithm": "spsa", "correction": dict(zip(scope.modes, x.tolist())), "final_metric": scope.true_metric(x),
            "evaluations": scope.evaluations, "trace": trace, "residual_rms_rad": scope.residual_rms(x)}


ALGORITHMS = {"modal_parabolic": modal_parabolic, "spsa": spsa}


def compare(aberration: dict, budget: int, order: int = 2, photons: float | None = None, seed: int = 0,
            modes=(4, 5, 6, 7, 8, 9, 10, 11)) -> dict:
    """Run every public algorithm with the same evaluation budget on the same synthetic aberration."""
    out = {"budget": budget, "order": order, "photons": photons, "seed": seed, "results": {}}
    for name, fn in ALGORITHMS.items():
        scope = SyntheticMicroscope(dict(aberration), tuple(modes), order, photons=photons, seed=seed, budget=budget)
        out["initial_metric"] = scope.true_metric(np.zeros(len(modes)))
        kw = {"iterations": budget // 2} if name == "spsa" else {"passes": max(1, math.ceil(budget / (3 * len(modes))))}
        out["results"][name] = fn(scope, **kw)
    return out
