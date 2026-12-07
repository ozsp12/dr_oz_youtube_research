# Modeling the Universe

**Osvaldo L. Santos-Pereira, PhD**

Physics Institute, Universidade Federal do Rio de Janeiro (UFRJ)

A reproducible Python project for the background expansion of homogeneous and isotropic Friedmann–Lemaître–Robertson–Walker (FLRW) cosmologies. A single script calculates cosmic ages, expansion rates, cosmological distances, density parameters, and acceleration histories; validates the numerical calculations; and generates CSV tables and PNG figures.

The initial release provides **illustrative deterministic simulations**. Its parameter choices are inputs, not estimates obtained from observations. The project is intended to support subsequent research development and educational material for [Oz's research channel](https://www.youtube.com/@olsp1982).

## Scientific note

**Modeling the Universe: FLRW Expansion, Cosmological Distances, and Reproducible Numerical Experiments** develops the theory, numerical methods, results, validation, and bibliographic review of this project.

- [Read the complete note (PDF)](modeling_universe_note_v01.pdf).
- [LaTeX source](modeling_universe_note_v01.tex), with its bibliography and numerical tables included directly.
- [Source and data archive](modeling_universe_note_v01_source.zip), including the scripts, CSV tables, metadata, and PNG figures needed to reproduce the work.
- [Document build manifest](note_manifest.json), recording the numerical snapshot and checksums of manuscript inputs and deliverables.

The note derives the FLRW equations, CPL evolution, time and distance relations, and exact analytic benchmarks. It discusses the eight-model results, distinguishes the roles of the 79 numerical checks, and reviews 25 bibliographic and software/data references. The numerical results refer to the frozen [version 1.0.1 snapshot](https://github.com/ozsp12/dr_oz_youtube_research/tree/adb66cdfa9ca452b73aa526323085f9f02326620); the default parameters are illustrative inputs, with no observational likelihood fitted.

To render the five article figures from the existing tables and compile the note:

```bash
python build_note_figures.py
latexmk -lualatex modeling_universe_note_v01.tex
```

The rendering helper reads the stored CSVs and performs no cosmological integrations. The main `simulate_universe.py` remains the single entry point for all numerical calculations and the six presentation figures. The article figures are PNG files named `note_*.png`, stored alongside the presentation figures in `figures/` at the project root. The compiled PDF is a document, while all figure assets use PNG only.

## Run the project

Python 3.10 or newer is required. From this project folder, install the dependencies and run:

```bash
python -m pip install -r requirements.txt
python simulate_universe.py
```

The script runs without a graphical display. The default output directory is the project root containing the script, regardless of the directory from which Python is invoked. The `figures/` and `tables/` folders are created directly in this project root. Numerical tables and figures are generated in the same run. The committed outputs can be examined immediately in the [results report](RESULTS.md).

To change the cosmological inputs and sampling:

```bash
python simulate_universe.py --H0 67.4 --omega-m 0.315 --omega-r 9.2e-5 --samples 900 --output results_custom
```

These arguments define a new illustrative parameter choice; supplying them does not perform an observational fit. `--H0` applies to all eight models. `--omega-m` and `--omega-r` apply to the five cosmological scenarios, while the three analytic benchmarks retain their defining density parameters.

To run the numerical checks alone:

```bash
python simulate_universe.py --check-only
```

| Option | Default | Meaning |
|---|---:|---|
| `--H0` | `70` | Present Hubble parameter, in km s⁻¹ Mpc⁻¹ |
| `--omega-m` | `0.3` | Present matter density parameter for the scenarios |
| `--omega-r` | `9e-5` | Present effective massless-radiation density parameter for the scenarios |
| `--samples` | `600` | Sampling resolution for the numerical grids |
| `--z-max` | `1100` | Largest redshift in the observable tables |
| `--a-min` | `1e-6` | Smallest scale factor in the expansion-history tables |
| `--a-max` | `2` | Largest scale factor in the expansion-history tables |
| `--output` | Project root containing the script | Destination for regenerated results |
| `--check-only` | Off | Run the numerical validation suite |

The script requires at least 50 base samples, $0<z_{\max}\leq10^6$, $10^{-10}\leq a_{\min}<0.1$, and $1\leq a_{\max}\leq3$. Matter must be positive, radiation nonnegative, and their sum less than 0.95 so that every comparison scenario has positive dark energy. Parameter choices without a connected expanding branch, or closed-model distances reaching the first antipode, are rejected. These broad numerical bounds do not extend the physical approximations listed below.

## Cosmological models

All models use the normalization $a(t_0)=1$ and $1+z=a^{-1}$. Matter is pressureless, radiation has equation of state $w_r=1/3$, and the curvature parameter follows the convention $\Omega_{k0}>0$ for negative spatial curvature. The present dark-energy density is calculated by closure,

$$
\Omega_{\mathrm{de},0}=1-\Omega_{m0}-\Omega_{r0}-\Omega_{k0}.
$$

The default suite uses $H_0=70\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$. Its five scenarios share $\Omega_{m0}=0.3$ and $\Omega_{r0}=9\times10^{-5}$.

| Model key | Model | $\Omega_{m0}$ | $\Omega_{r0}$ | $\Omega_{k0}$ | $w_0$ | $w_a$ |
|---|---|---:|---:|---:|---:|---:|
| `lcdm_flat` | Flat ΛCDM reference | 0.3 | 0.00009 | 0 | −1 | 0 |
| `lcdm_open` | Open ΛCDM | 0.3 | 0.00009 | 0.05 | −1 | 0 |
| `lcdm_closed` | Closed ΛCDM | 0.3 | 0.00009 | −0.05 | −1 | 0 |
| `wcdm_flat` | Flat constant-$w$ dark energy | 0.3 | 0.00009 | 0 | −0.9 | 0 |
| `cpl_flat` | Flat evolving dark energy | 0.3 | 0.00009 | 0 | −0.9 | 0.2 |
| `einstein_de_sitter` | Matter-only analytic benchmark | 1 | 0 | 0 | Inactive | Inactive |
| `radiation_only` | Radiation-only analytic benchmark | 0 | 1 | 0 | Inactive | Inactive |
| `milne` | Empty open analytic benchmark | 0 | 0 | 1 | Inactive | Inactive |

The first row therefore has $\Omega_{\mathrm{de},0}=0.69991$. The last three rows have no dark energy. Their common value of $H_0$ provides a controlled comparison of expansion histories. The Milne solution is an expanding FLRW chart of flat spacetime; its reported age is the proper time from $a=0$ in that chart, rather than the age of a hot Big Bang universe.

### Expansion and density evolution

The dark-energy equation of state uses the Chevallier–Polarski–Linder (CPL) form [2, 3],

$$
w(a)=w_0+w_a(1-a),\qquad
f_{\mathrm{de}}(a)=a^{-3(1+w_0+w_a)}\exp\!\left[3w_a(a-1)\right].
$$

The dimensionless Hubble function is

$$
E^2(a)=\frac{H^2(a)}{H_0^2}
=\Omega_{r0}a^{-4}+\Omega_{m0}a^{-3}
+\Omega_{k0}a^{-2}+\Omega_{\mathrm{de},0}f_{\mathrm{de}}(a).
$$

Each evolving density parameter is its corresponding term divided by $E^2(a)$. Thus $\Omega_r(a)+\Omega_m(a)+\Omega_k(a)+\Omega_{\mathrm{de}}(a)=1$. Here $\Omega_k$ is a signed geometric contribution, not a material fluid density.

The acceleration diagnostic is the deceleration parameter,

$$
q(a)=-\frac{a\ddot a}{\dot a^2}
=\frac{2\Omega_{r0}a^{-4}+\Omega_{m0}a^{-3}
+[1+3w(a)]\Omega_{\mathrm{de},0}f_{\mathrm{de}}(a)}{2E^2(a)}.
$$

Negative $q$ denotes accelerated expansion. Curvature contributes to $E^2$ but does not appear as a separate term in the numerator of $q$.

### Cosmic time and distances

The cosmic age and lookback time are

$$
t(a)=\frac{1}{H_0}\int_0^a\frac{da'}{a'E(a')},\qquad
t_{\mathrm{L}}(z)=t_0-t\!\left((1+z)^{-1}\right).
$$

The implementation evaluates the age and lookback integrals directly so that small ages or small lookback times do not depend on subtracting nearly equal numbers. The lower boundary of the age integral is $a=0$; `--a-min` sets the first sampled scale factor, not a replacement for that integration boundary.

Following the distance conventions of Hogg [1], define $D_H=c/H_0$ and use $E(z)$ as shorthand for $E((1+z)^{-1})$:

$$
\chi(z)=\int_0^z\frac{dz'}{E(z')},\qquad D_C(z)=D_H\chi(z).
$$

The transverse comoving distance is

$$
D_M(z)=D_H
\begin{cases}
\sinh(\sqrt{\Omega_{k0}}\,\chi)/\sqrt{\Omega_{k0}}, & \Omega_{k0}>0,\\
\chi, & \Omega_{k0}=0,\\
\sin(\sqrt{|\Omega_{k0}|}\,\chi)/\sqrt{|\Omega_{k0}|}, & \Omega_{k0}<0.
\end{cases}
$$

The angular-diameter distance, luminosity distance, and distance modulus are

$$
D_A(z)=\frac{D_M(z)}{1+z},\qquad
D_L(z)=(1+z)D_M(z),\qquad
\mu(z)=5\log_{10}\!\left(\frac{D_L(z)}{\mathrm{Mpc}}\right)+25.
$$

The distance modulus is undefined at $z=0$ and is exported as an empty CSV field there. Distances are given in Mpc, ages in Gyr, and Hubble parameters in km s⁻¹ Mpc⁻¹. Numerical quadrature uses SciPy's adaptive integration routines [4].

The requested relative and absolute integration tolerances are $2\times10^{-10}$ and $5\times10^{-13}$, respectively, applied to the scaled dimensionless integrals. Increasing `--samples` refines the exported grids and curves; it does not set integration accuracy. The scaled age integral and the light-path integrals in $u=\ln(1+z)$ are evaluated adaptively at each sample. Integration convergence warnings stop the run.

## Tables and reproducibility

| Output | Contents |
|---|---|
| [Observables](tables/observables.csv) | Full redshift grid for every model: $a$, $H$, $E$, age, lookback time, four distances, distance modulus, $q$, and density parameters |
| [Expansion history](tables/expansion_history.csv) | Evolution sampled in scale factor, including the illustrative future interval $1<a\leq2$ |
| [Model summary](tables/model_summary.csv) | Input parameters, present age, present deceleration, and transition redshifts when defined |
| [Selected redshifts](tables/selected_redshifts.csv) | Direct evaluations at $z=0,0.1,0.5,1,2,3,5,10,100,1100$, retaining values within `--z-max` and adding the requested upper endpoint |
| [Validation results](tables/validation.csv) | Numerical check, model, measured error, tolerance, pass status, and explanation |
| [Data dictionary](data_dictionary.csv) | Column definitions and units |
| [Run metadata](metadata.json) | Runtime settings, physical constants, numerical tolerances, dependency versions, script hash, and output checksums |
| [Readable results](RESULTS.md) | Generated comparison tables and figure links |

CSV files use comma separators, decimal points, and explicit column names. Empty numeric fields indicate quantities that are undefined or unavailable for the given model and domain. They should not be interpreted as zero. The selected-redshift table is evaluated at those redshifts directly; its entries do not rely on rounding the closest grid sample.

Transition redshifts are conditional on the stated model and search domain. Matter–radiation equality may lie above the maximum redshift of the observable tables, because the expansion-history grid extends to smaller scale factors. For example, with the reference parameters, equality occurs at $a=\Omega_{r0}/\Omega_{m0}=3\times10^{-4}$. The summary and run metadata specify the relevant inputs and bounds.

## Figure assets

The six presentation figures generated by `simulate_universe.py` use PNG format, a 16:9 layout, and 1920 × 1080 pixels. Axes and tables include their units. They are saved in `figures/` directly under the project root. The additional article figures generated by `build_note_figures.py` use a 6.6-inch width at 300 dpi with labels sized for the scientific note.

| Figure | Purpose |
|---|---|
| [Expansion history](figures/expansion_history.png) | Compare the scale factor as a function of cosmic age |
| [Hubble history](figures/hubble_history.png) | Compare the expansion rate and departures from the reference model |
| [Density evolution](figures/density_evolution.png) | Track the reference model's radiation, matter, and dark-energy contributions |
| [Cosmological distances](figures/cosmological_distances.png) | Compare distance definitions and model dependence |
| [Deceleration parameter](figures/deceleration_parameter.png) | Identify decelerated and accelerated epochs |
| [Selected-redshift table](figures/selected_redshifts.png) | Provide a compact numerical reference suitable for display |

## Numerical validation and scope

Every full run includes checks against analytic matter-only, radiation-only, and Milne solutions, together with the analytic age of a flat matter-plus-cosmological-constant model. Additional checks cover the near-flat curvature limit, the low-redshift Hubble law, a numerical derivative of $H$ for $q$, density closure, distance duality, time ordering, and tighter quadrature tolerances. The exported validation table records the measured errors and acceptance thresholds.

Passing these checks establishes numerical consistency for the tested models and domain. It does not establish agreement with observations. The effective radiation component scales as $a^{-4}$ throughout the calculation; neutrino mass transitions, changes in relativistic degrees of freedom, recombination, perturbations, and inflation are outside this initial background model. The future CPL curves illustrate the chosen parametrization over the requested scale-factor interval; extrapolating them to the far future requires additional physical assumptions.

No observational catalogue, likelihood, parameter posterior, or statistical uncertainty is included in this release. Observational calibration and inference can be added once a specific research question and dataset are chosen.

## References

[1] Hogg, D. W. (1999). *Distance measures in cosmology*. [arXiv:astro-ph/9905116](https://arxiv.org/abs/astro-ph/9905116).

[2] Chevallier, M., and Polarski, D. (2001). Accelerating universes with scaling dark matter. *International Journal of Modern Physics D*, **10**, 213–223. [doi:10.1142/S0218271801000822](https://doi.org/10.1142/S0218271801000822). [arXiv:gr-qc/0009008](https://arxiv.org/abs/gr-qc/0009008).

[3] Linder, E. V. (2003). Exploring the expansion history of the universe. *Physical Review Letters*, **90**, 091301. [doi:10.1103/PhysRevLett.90.091301](https://doi.org/10.1103/PhysRevLett.90.091301). [arXiv:astro-ph/0208512](https://arxiv.org/abs/astro-ph/0208512).

[4] SciPy developers. *scipy.integrate.quad*: adaptive quadrature documentation. [Official documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html).
