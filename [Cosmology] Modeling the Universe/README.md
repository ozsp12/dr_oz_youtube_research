# Modeling the Universe

**Osvaldo L. Santos-Pereira, PhD**
Physics Institute, Universidade Federal do Rio de Janeiro (UFRJ)

Reproducible simulations of homogeneous and isotropic FLRW cosmologies, with numerical tables, PNG figures, and a complete scientific note. The models use prescribed illustrative parameters; the project does not fit observational data.

## Run

Python 3.10 or newer is required. From this project directory:

```bash
python -m pip install -r requirements.txt
python simulate_universe.py
```

The single simulation command runs the numerical checks, writes five simulation CSVs, their column dictionary, a readable summary, and run metadata to `tables/`, and generates all **11 PNG figures** in `figures/`: six presentation figures and five figures formatted for the note. Its default output is this project directory, even when the script is called from elsewhere.

To run only the numerical checks:

```bash
python simulate_universe.py --check-only
```

To explore another parameter choice in a separate output directory:

```bash
python simulate_universe.py --H0 67.4 --omega-m 0.315 --omega-r 9.2e-5 --output results_custom
```

That directory receives its own `tables/` and `figures/`. The manuscript's prose and embedded numerical tables remain fixed to the reference calculation; rerunning the simulator does not rewrite them. Use a separate output directory for parameter experiments to keep the figures accompanying the note consistent with its stated inputs.

## Read and inspect

| Material | Location |
|---|---|
| Complete theory, numerical results, and bibliography | [Scientific note (PDF)](paper/modeling_universe_note_v01.pdf) |
| Editable manuscript | [LaTeX source](paper/modeling_universe_note_v01.tex) |
| Readable numerical summary | [Results and figure guide](tables/README.md) |
| Full simulation outputs | [CSV tables](tables/) |
| Column definitions and units | [Data dictionary](tables/data_dictionary.csv) |
| Current run settings, versions, and checksums | [Simulation metadata](tables/metadata.json) |
| Manuscript build and reference-run provenance | [Document manifest](paper/note_manifest.json) |
| Presentation and article graphics | [PNG figures](figures/) |

## Defaults and scope

The default run uses $H_0=70\,\mathrm{km\,s^{-1}\,Mpc^{-1}}$, $\Omega_{m0}=0.3$, and $\Omega_{r0}=9\times10^{-5}$. It compares flat, open, and closed ΛCDM, flat constant-$w$ dark energy, and flat CPL dark energy, together with the Einstein–de Sitter, radiation-only, and Milne analytic benchmarks. Dark-energy density is fixed by the Friedmann closure relation.

The observable grid spans $0\leq z\leq1100$; the expansion history spans $10^{-6}\leq a\leq2$. Use `--samples`, `--z-max`, `--a-min`, and `--a-max` to adjust sampling and bounds. `python simulate_universe.py --help` lists the options.

The calculation includes the expansion rate, cosmic age, lookback time, four cosmological distances, distance modulus, density parameters, and deceleration. Radiation is treated as an effective massless component. Massive-neutrino transitions, recombination, perturbations, and observational likelihoods are outside this model. Numerical acceptance thresholds are distinct from physical parameter uncertainties.

## Compile the note

The note contains its bibliography and numerical tables directly. With a standard LaTeX distribution, compile from this project directory:

```bash
latexmk -cd -lualatex paper/modeling_universe_note_v01.tex
```

The manuscript analyses the frozen [simulation version 1.0.1 snapshot](https://github.com/ozsp12/dr_oz_youtube_research/tree/adb66cdfa9ca452b73aa526323085f9f02326620). Current script and output hashes are recorded separately in `tables/metadata.json`. The helper in `paper/` renders article figures from the generated CSVs and is invoked by the simulation command; it performs no additional cosmological integrations. All figure assets are PNG files; the PDF is the compiled document.
