#!/usr/bin/env python3
"""Render manuscript figures from the existing FLRW simulation CSVs.

Run ``python simulate_universe.py`` for the complete simulation and figure build,
or ``python paper/build_note_figures.py`` from the project root to redraw these
figures from existing tables. Paths are resolved independently of the working
directory; ``--project`` selects the directory containing ``tables/``. The utility performs
no new cosmological calculation. It exports PNG figures 6.6 inches wide at
300 dpi, with 10–11 pt text intended for a full-width article figure.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = (
    ("lcdm_flat", "Flat ΛCDM", "#154766", "-"),
    ("lcdm_open", "Open ΛCDM", "#40879D", "-"),
    ("lcdm_closed", "Closed ΛCDM", "#B75E3A", "-"),
    ("wcdm_flat", "Flat wCDM", "#367D65", "-"),
    ("cpl_flat", "Flat CPL", "#8064A2", "-"),
    ("einstein_de_sitter", "Einstein–de Sitter", "#828A93", "--"),
    ("radiation_only", "Radiation only", "#B79343", "-."),
    ("milne", "Milne", "#353F4A", ":"),
)
WIDTH_INCHES = 6.6
DPI = 300


def read_table(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read numeric CSV columns, grouping rows by the documented model key."""
    groups: dict[str, dict[str, list[float]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "model" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a 'model' column")
        fields = [key for key in reader.fieldnames if key != "model"]
        for row in reader:
            columns = groups.setdefault(row["model"], {field: [] for field in fields})
            for field in fields:
                columns[field].append(float(row[field]) if row[field] else np.nan)
    missing = {key for key, *_ in MODELS} - set(groups)
    if missing:
        raise ValueError(f"{path}: missing models {sorted(missing)}")
    return {
        key: {column: np.asarray(values, dtype=float) for column, values in cols.items()}
        for key, cols in groups.items()
    }


def configure() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#62717C",
        "axes.linewidth": 0.7,
        "grid.color": "#D8DFE4",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.8,
        "axes.labelcolor": "#263746",
        "text.color": "#263746",
        "xtick.color": "#394D5B",
        "ytick.color": "#394D5B",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans",
    })


def decorate(axes) -> None:
    for ax in np.atleast_1d(axes):
        ax.set_axisbelow(True)
        ax.grid(True, which="major")
        ax.tick_params(direction="out", width=0.7, length=3.5)
        ax.tick_params(which="minor", width=0.5, length=2)


def line_style(index: int) -> dict:
    _, _, color, style = MODELS[index]
    return {"color": color, "ls": style, "lw": 2.0 if index == 0 else 1.45}


def shared_legend(fig, ax, *, top=True, ncol=3) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center" if top else "lower center",
        bbox_to_anchor=(0.54, 0.995 if top else 0.012),
        ncol=ncol, columnspacing=1.3, handletextpad=0.5,
        handlelength=2.2, labelspacing=0.5,
    )


def save(fig, folder: Path, name: str) -> None:
    """Keep the physical width fixed; do not tight-crop the exported image."""
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{name}.png"
    fig.savefig(destination, dpi=DPI)
    plt.close(fig)
    print(destination)


def build(project: Path) -> None:
    histories = read_table(project / "tables" / "expansion_history.csv")
    observations = read_table(project / "tables" / "observables.csv")
    bobs = observations["lcdm_flat"]
    bhist = histories["lcdm_flat"]
    z = bobs["z"]
    for key, *_ in MODELS:
        if not np.array_equal(observations[key]["z"], z):
            raise ValueError("The observable tables must use the same redshift grid.")
    folder = project / "figures"
    configure()

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_INCHES, 6.8))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.09, top=0.85, hspace=0.38)
    for index, (key, label, *_rest) in enumerate(MODELS):
        h = histories[key]
        axes[0].plot(h["age_Gyr"], h["a"], label=label, **line_style(index))
        early = h["a"] <= 0.1
        axes[1].loglog(h["age_Gyr"][early], h["a"][early], **line_style(index))
    axes[0].axhline(1, color="#8B9AA5", lw=0.8, ls=":")
    axes[0].set(xlabel="Cosmic age [Gyr]", ylabel=r"Scale factor $a$", ylim=(0, bhist["a"][-1]))
    axes[0].set_xlim(left=0)
    axes[1].set(xlabel="Cosmic age [Gyr]", ylabel=r"Scale factor $a$")
    decorate(axes)
    shared_legend(fig, axes[0])
    save(fig, folder, "note_expansion_history")

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_INCHES, 6.2), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.10, top=0.88, hspace=0.12)
    recent = z <= min(10, z[-1])
    for index, (key, label, *_rest) in enumerate(MODELS[:5]):
        h = observations[key]["H_km_s_Mpc"]
        axes[0].plot(z[recent], h[recent], label=label, **line_style(index))
        axes[1].plot(z[recent], 100 * (h[recent] / bobs["H_km_s_Mpc"][recent] - 1), **line_style(index))
    axes[0].set(ylabel=r"$H(z)$ [km s$^{-1}$ Mpc$^{-1}$]")
    axes[1].axhline(0, color="#8B9AA5", lw=0.7)
    axes[1].set(xlabel=r"Redshift $z$", ylabel=r"$\Delta H/H_{\rm ref}$ [%]", xlim=(0, min(10, z[-1])))
    decorate(axes)
    shared_legend(fig, axes[0])
    save(fig, folder, "note_hubble_history")

    fig, ax = plt.subplots(figsize=(WIDTH_INCHES, 3.65))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.18, top=0.85)
    for column, label, color in (
        ("omega_r", "Radiation", "#B79343"),
        ("omega_m", "Matter", "#154766"),
        ("omega_de", "Dark energy", "#8064A2"),
    ):
        ax.semilogx(bhist["a"], bhist[column], lw=1.8, color=color, label=label)
    if bhist["a"][-1] > 1:
        ax.axvspan(1, bhist["a"][-1], color="#F0F3F5", zorder=-2)
    ax.axvline(1, color="#8B9AA5", lw=0.8, ls=":")
    ax.set(xlabel=r"Scale factor $a$", ylabel=r"Density parameter $\Omega_i(a)$",
           xlim=(bhist["a"][0], bhist["a"][-1]), ylim=(-0.025, 1.025))
    decorate(ax)
    shared_legend(fig, ax)
    save(fig, folder, "note_density_evolution")

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_INCHES, 6.8))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.185, top=0.98, hspace=0.37)
    positive = z > 0
    for key, label, color, style in (
        ("D_C_Mpc", r"$D_C$ (radial comoving)", "#154766", "-"),
        ("D_M_Mpc", r"$D_M$ (transverse comoving)", "#40879D", "--"),
        ("D_A_Mpc", r"$D_A$ (angular diameter)", "#367D65", "-"),
        ("D_L_Mpc", r"$D_L$ (luminosity)", "#B75E3A", "-"),
    ):
        axes[0].loglog(z[positive], bobs[key][positive], color=color, ls=style, lw=1.7, label=label)
    axes[0].set(xlabel=r"Redshift $z$", ylabel="Distance [Mpc]")
    axes[0].legend(loc="upper left", fontsize=10, handlelength=2.0, labelspacing=0.3)
    nearby = (z > 0) & (z <= min(5, z[-1]))
    for index, (key, label, *_rest) in enumerate(MODELS[:5]):
        dl = observations[key]["D_L_Mpc"]
        axes[1].plot(z[nearby], 100 * (dl[nearby] / bobs["D_L_Mpc"][nearby] - 1),
                     label=label, **line_style(index))
    axes[1].axhline(0, color="#8B9AA5", lw=0.7)
    axes[1].set(xlabel=r"Redshift $z$", ylabel=r"$\Delta D_L/D_{L,\rm ref}$ [%]", xlim=(0, min(5, z[-1])))
    decorate(axes)
    shared_legend(fig, axes[1], top=False)
    save(fig, folder, "note_cosmological_distances")

    fig, ax = plt.subplots(figsize=(WIDTH_INCHES, 3.95))
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.80)
    recent = z <= min(5, z[-1])
    for index, (key, label, *_rest) in enumerate(MODELS[:5]):
        ax.plot(z[recent], observations[key]["q"][recent], label=label, **line_style(index))
    ax.axhline(0, color="#6C7B86", lw=0.8, ls="--")
    ylo, yhi = ax.get_ylim()
    if ylo < 0:
        ax.axhspan(ylo, 0, color="#F0F3F5", zorder=-2)
    ax.set(xlabel=r"Redshift $z$", ylabel=r"Deceleration parameter $q(z)$",
           xlim=(0, min(5, z[-1])), ylim=(ylo, yhi))
    decorate(ax)
    shared_legend(fig, ax)
    save(fig, folder, "note_deceleration_parameter")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Output root containing tables/ (default: the project root above this paper/ directory).")
    args = parser.parse_args()
    build(args.project.expanduser().resolve())


if __name__ == "__main__":
    main()
