# WavefrontLab

**Find out how well a distorted wavefront can be corrected from image brightness alone, within a fixed number of measurements.**

Public Preview 0.9.0 · MIT licence · Python 3.10 or newer · simulation only, no measured data

![Aberration, correction and residual phase, the focus before and after, the Zernike coefficients and the signal during correction](https://raw.githubusercontent.com/MR-AMJAD/WavefrontLab/main/docs/images/hero.png)

*One synthetic case calculated with this package. The corrector has modes 4 to 11, so modes 12 to 15 stay. One case is an illustration, not a ranking of the two methods.*

* **Zernike decomposition** of reproducible synthetic aberrations, in radians RMS
* **Sensorless adaptive optics** with two published methods: modal correction and SPSA
* **A hard measurement budget** with photon noise, so methods are compared at equal exposure
* **Phase modulator calibration** with the remaining phase error

## Quick start

Install the release from PyPI in a virtual environment.

```bash
python -m pip install wavefrontlab
```

To install from source instead, put this repository and [OpticalAgent](https://github.com/MR-AMJAD/OpticalAgent), which contains the
shared package `opticalagent-core`, side by side in one folder and run there:

```
python -m pip install ./OpticalAgent/packages/opticalagent-core ./WavefrontLab
python -m wavefrontlab demo --out demo_report
```

The second command writes an illustrated report, `demo_report/REPORT.html`. Or compare the methods directly:

Both methods on 20 synthetic aberrations, with the same budget of 120 measurements and about 2000 photons per measurement at
perfect correction:

```python
from statistics import mean
from wavefrontlab.aberrations import random_aberration
from wavefrontlab.ao import compare

start, final = [], {"modal_parabolic": [], "spsa": []}
for seed in range(20):
    run = compare(random_aberration(1.0, seed), budget=120, order=3, photons=2000, seed=seed)
    start.append(run["initial_metric"])
    for name, result in run["results"].items():
        final[name].append(result["final_metric"])
print(f"before correction  {mean(start):.2f}")
for name, values in final.items():
    print(f"{name:18s} {mean(values):.2f}  (range {min(values):.2f} to {max(values):.2f})")
```

```text
before correction  0.11
modal_parabolic    0.61  (range 0.30 to 0.95)
spsa               0.59  (range 0.29 to 0.89)
```

The metric is 1 without aberration. It cannot reach 1 here: the aberrations contain Zernike modes 5 to 15 and the
corrector has modes 4 to 11, which leaves 0.39 rad RMS on average. With this budget and these default settings the two
methods are close; other settings can change the order.

## One correction, step by step

![Animation: remaining phase, focus, Zernike coefficients and signal during a modal correction with 120 measurements](https://raw.githubusercontent.com/MR-AMJAD/WavefrontLab/main/docs/images/correction_steps.png)

*The case of the first figure with the modal method. The signal rises from 0.10 to 0.69 with the first 33 measurements. The other 87 change
little and end at 0.68: the noise limits the fine adjustment, and the largest remaining term is mode 14, which this corrector cannot make.*

## More than one case

![Signal before and after correction for 20 aberrations, and the phase error of a modulator with and without calibration](https://raw.githubusercontent.com/MR-AMJAD/WavefrontLab/main/docs/images/methods.png)

*Left: the 20 cases of the example above. The weakest results belong to aberrations with a large share outside the corrector. Right: phase
error of a synthetic modulator, first with an assumed linear response and then with its measured response.*

## The engineering problem

Tissue and imperfect optics distort the wavefront and dim a multiphoton image. Without a wavefront sensor, a
correction must be found from the image brightness alone, and every trial costs exposure. The useful question is
therefore not which method wins eventually but how good the correction is after a fixed number of measurements. This
package

* creates reproducible synthetic aberrations,
* runs correction methods under a hard measurement budget with photon noise,
* calibrates the grey-level response of a synthetic phase modulator and reports the remaining phase error.

## More commands

```
python -m wavefrontlab run adaptive_optics --set budget=120 order=3 seed=3
python -m wavefrontlab examples --out example_runs
```

`run` prints one result. `examples` writes result folders with inputs, outputs and SHA-256 hashes, which `verify` can check and recalculate.
Development installs, offline installation and the whole family are described in `docs/INSTALL.md` of the OpticalAgent repository.

## Mathematical foundations

The pupil phase is a sum of Noll-ordered Zernike polynomials, $\phi = \sum_j c_j Z_j$, with $c_j$ in radians RMS. The focus
is the Fourier transform of the pupil, and the metric for excitation of order $n$ is

$$
M = \frac{\sum I^n}{\sum I_0^n}, \qquad I = \left| \mathcal{F}\{ P\, e^{i(\phi - \phi_c)} \} \right|^2 .
$$

*Modal correction* measures three values per mode, at $c-b$, $c$ and $c+b$, and moves to the vertex of a parabola through
$\ln M$:

$$
\Delta c = \frac{b}{2}\, \frac{\ln M_- - \ln M_+}{\ln M_- + \ln M_+ - 2 \ln M_0} .
$$

*SPSA* (Spall, 1992) changes all modes at once in a random direction $\Delta_k$ and needs two measurements per step:

$$
\hat g_k = \frac{M(c_k + \gamma_k \Delta_k) - M(c_k - \gamma_k \Delta_k)}{2 \gamma_k \Delta_k} .
$$

For small aberrations the peak ratio follows $S \approx e^{-\sigma^2}$, with $\sigma$ the phase in radians RMS. The modulator is
measured by four-step interferometry, $\varphi = \mathrm{atan2}(I_4 - I_2,\, I_1 - I_3)$, and its response is inverted into a
lookup table.

## Validation evidence

| check | result |
|---|---|
| One mode of 0.5 rad, modal correction | recovered within 0.03 rad |
| Metric at the known correction | 1 within 1e-12, lower when one coefficient is changed |
| $e^{-\sigma^2}$ against the direct pupil average at 0.3 rad | 0.914 and 0.915 |
| Measurement budget | never exceeded; an extra measurement raises an error |
| Modulator phase error, calibrated against assumed linear response | 0.011 and 0.468 rad RMS (8 bit; quantisation alone 0.008) |

The checks are part of the test suite. They compare the code with known synthetic truth, not with an experiment.

## Known limitations

* Scalar focus model: no polarisation or high-NA effects. ThreePhotonSim covers the vectorial focus.
* The corrector is ideal and uses the same Zernike basis as the aberration. Real mirrors and modulators do not.
* Photon noise only: no detector read noise, background, bleaching or sample motion.
* The modulator model has no pixel crosstalk, spatial non-uniformity or temperature drift.
* The settings of both methods are fixed defaults, not tuned for each case.

## Status

Tested on Windows 11 with Python 3.12 and 3.13. Python 3.10 and 3.11, Linux and macOS are not tested yet, and the workflow in
`.github/workflows` has not run on GitHub. The interface can still change before version 1.0.

## Tests

With the package installed, from this folder:

```
python -m unittest discover -s tests
```

The tests recalculate the stored results in `examples/results`, run the Python examples of this page and compare their
output with the text shown.

## Figures

The figures on this page are calculated, not drawn: `python docs/figures/readme_figures.py` makes them again with the installed package,
and `python docs/figures/animation.py` makes the animation. Both need matplotlib.

## The four repositories

| repository | what it does |
|---|---|
| [OpticalAgent](https://github.com/MR-AMJAD/OpticalAgent) | the application: requirement, selection, diagnosis, correction, verification, report |
| [ThreePhotonSim](https://github.com/MR-AMJAD/ThreePhotonSim) | vectorial focusing and multiphoton excitation |
| [WavefrontLab](https://github.com/MR-AMJAD/WavefrontLab) | aberrations, sensorless adaptive optics, modulator calibration |
| [OptoMechanicalDesigner](https://github.com/MR-AMJAD/OptoMechanicalDesigner) | lens mounts, clearances, CAD export, tolerance yield |

## References

* R. J. Noll, J. Opt. Soc. Am. 66, 207 (1976). [doi:10.1364/JOSA.66.000207](https://doi.org/10.1364/JOSA.66.000207)
* V. N. Mahajan, J. Opt. Soc. Am. 73, 860 (1983). [doi:10.1364/JOSA.73.000860](https://doi.org/10.1364/JOSA.73.000860)
* J. C. Spall, IEEE Trans. Autom. Control 37, 332-341 (1992). [doi:10.1109/9.119632](https://doi.org/10.1109/9.119632)
* N. Ji, Nat. Methods 14, 374-380 (2017). [doi:10.1038/nmeth.4218](https://doi.org/10.1038/nmeth.4218)

The full list is in [REFERENCES.md](https://github.com/MR-AMJAD/WavefrontLab/blob/main/REFERENCES.md), the dependencies are in [DEPENDENCIES.md](https://github.com/MR-AMJAD/WavefrontLab/blob/main/DEPENDENCIES.md).

## Licence

MIT. See [LICENSE](https://github.com/MR-AMJAD/WavefrontLab/blob/main/LICENSE).
