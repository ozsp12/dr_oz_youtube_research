#!/usr/bin/env python3
"""Modeling the Universe: simulate FLRW backgrounds and export tables and figures.

Run: python simulate_universe.py
Check: python simulate_universe.py --check-only
See README.md for equations, assumptions, CLI options and scientific references.

Dimensional quantities use km, Mpc and Gyr.

Radiation is an effective, separately conserved massless fluid. Dark energy
uses w(a)=w0+wa(1-a), including Lambda when w0=-1 and wa=0. All ages refer to
the expanding branch connected to a=0; a model with no such finite origin is
outside the supported domain. No observational likelihood or fit is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import warnings

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq

C_KM_S = 299792.458
MPC_KM = 3.0856775814913673e19
GYR_S = 31557600000000000.0
QUAD_RTOL = 2.0e-10
QUAD_ATOL = 5.0e-13
QUAD_LIMIT = 250


def _quad(function, lower, upper, *, rtol=QUAD_RTOL, atol=QUAD_ATOL):
    """Integrate a dimensionless quantity and fail on convergence warnings."""
    if lower == upper:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        value, estimated_error = quad(
            function, lower, upper, epsrel=rtol, epsabs=atol, limit=QUAD_LIMIT
        )
    if not math.isfinite(value) or not math.isfinite(estimated_error):
        raise ValueError("Quadrature produced a non-finite result.")
    return float(value)


def _positive_a(a):
    values = np.asarray(a, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError("Scale factors must be finite and strictly positive.")
    return values


def _nonnegative_z(z):
    values = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Observable redshifts must be finite and nonnegative.")
    return values


@dataclass(frozen=True)
class Model:
    """An expanding FLRW background with a derived closure density.

    Omega_k>0 denotes negative spatial curvature (open); Omega_k<0 denotes
    positive spatial curvature (closed). The curvature fraction is geometric,
    rather than the density of a material fluid. H0 is in km/s/Mpc.
    """
    key: str
    label: str
    kind: str
    H0: float
    omega_m: float
    omega_r: float
    omega_k: float
    w0: float = -1.0
    wa: float = 0.0

    def __post_init__(self):
        values = (self.H0, self.omega_m, self.omega_r, self.omega_k, self.w0, self.wa)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{self.key}: model parameters must be finite.")
        if self.H0 <= 0 or self.omega_m < 0 or self.omega_r < 0:
            raise ValueError(f"{self.key}: H0 must be positive; matter/radiation nonnegative.")
        if 1.0 - self.omega_m - self.omega_r - self.omega_k < -1.0e-14:
            raise ValueError(f"{self.key}: closure would give a negative dark-energy density.")
        if self.kind not in {"scenario", "benchmark"}:
            raise ValueError("kind must be 'scenario' or 'benchmark'.")
        if self.omega_m == 0.0 and self.omega_r == 0.0 and self.omega_k <= 0.0:
            raise ValueError(
                f"{self.key}: finite-origin ages require positive matter, radiation "
                "or open curvature; pure dark-energy universes are outside this implementation."
            )
        # E(1)=1 follows from closure; checking it also detects malformed inputs.
        self.E(1.0)

    @property
    def omega_de(self):
        return max(0.0, 1.0 - self.omega_m - self.omega_r - self.omega_k)

    @property
    def hubble_time_Gyr(self):
        return MPC_KM / self.H0 / GYR_S

    @property
    def hubble_distance_Mpc(self):
        return C_KM_S / self.H0

    def _scaled_e2_scalar(self, a):
        """P(a)=a^4 E(a)^2; removes the early radiation divergence."""
        if a <= 0.0 or not math.isfinite(a):
            raise ValueError("Scale factors must be finite and strictly positive.")
        de = 0.0
        if self.omega_de:
            exponent = (1.0 - 3.0 * (self.w0 + self.wa)) * math.log(a)
            exponent += 3.0 * self.wa * (a - 1.0)
            try:
                de = self.omega_de * math.exp(exponent)
            except OverflowError as exc:
                raise ValueError(f"{self.key}: dark-energy density overflow at a={a:g}.") from exc
        result = self.omega_r + self.omega_m * a + self.omega_k * a * a + de
        if result <= 0.0 or not math.isfinite(result):
            raise ValueError(
                f"{self.key}: E(a)^2 is nonpositive or non-finite at a={a:g}; "
                "this expanding branch cannot be integrated through a turnaround."
            )
        return result

    def _scaled_components(self, a):
        a = _positive_a(a)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            try:
                de = np.zeros_like(a)
                if self.omega_de:
                    de = self.omega_de * np.exp(
                        (1.0 - 3.0 * (self.w0 + self.wa)) * np.log(a)
                        + 3.0 * self.wa * (a - 1.0)
                    )
                terms = {
                    "omega_r": np.full_like(a, self.omega_r),
                    "omega_m": self.omega_m * a,
                    "omega_k": self.omega_k * a * a,
                    "omega_de": de,
                }
                total = sum(terms.values())
            except FloatingPointError as exc:
                raise ValueError(f"{self.key}: density overflow in the requested domain.") from exc
        if not np.all(np.isfinite(total)) or np.any(total <= 0.0):
            raise ValueError(f"{self.key}: E(a)^2 must remain positive on the expanding branch.")
        return terms, total

    def E(self, a):
        a = _positive_a(a)
        _, total = self._scaled_components(a)
        result = np.sqrt(total) / np.square(a)
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{self.key}: non-finite E(a) in the requested domain.")
        return result

    def fractions(self, a):
        """Return density fractions, including the signed curvature fraction."""
        terms, total = self._scaled_components(a)
        return {name: value / total for name, value in terms.items()}

    def q(self, a):
        a = _positive_a(a)
        fractions = self.fractions(a)
        w = self.w0 + self.wa * (1.0 - a)
        return 0.5 * (
            2.0 * fractions["omega_r"] + fractions["omega_m"]
            + (1.0 + 3.0 * w) * fractions["omega_de"]
        )

    def _age_dimensionless(self, a, *, rtol=QUAD_RTOL, atol=QUAD_ATOL):
        # H0*t = 1/E(a) * integral_0^1 x sqrt[P(a)/P(ax)] dx.
        # The integral stays O(1) at small a, so absolute tolerance does not
        # overwhelm the tiny age. Cosmic age is never t0 minus lookback.
        p_at_a = self._scaled_e2_scalar(a)
        sqrt_p = math.sqrt(p_at_a)
        integral = _quad(
            lambda x: x * sqrt_p / math.sqrt(self._scaled_e2_scalar(a * x)),
            0.0, 1.0, rtol=rtol, atol=atol,
        )
        return integral * a * a / sqrt_p

    @lru_cache(maxsize=32768)
    def _age_scalar(self, a):
        return self.hubble_time_Gyr * self._age_dimensionless(a)

    def age(self, a):
        a = _positive_a(a)
        result = np.array([self._age_scalar(float(x)) for x in a.ravel()]).reshape(a.shape)
        return float(result) if result.ndim == 0 else result

    def _light_integrals(self, z, *, rtol=QUAD_RTOL, atol=QUAD_ATOL):
        # u=ln(1+z) gives a well-conditioned finite interval even at z=1100.
        # Direct integration preserves small lookback times near z=0.
        upper = math.log1p(z)
        def inverse_e(u):
            a = math.exp(-u)
            return a * a / math.sqrt(self._scaled_e2_scalar(a))
        lookback = _quad(inverse_e, 0.0, upper, rtol=rtol, atol=atol)
        chi = _quad(lambda u: math.exp(u) * inverse_e(u), 0.0, upper, rtol=rtol, atol=atol)
        return lookback, chi

    def _transverse_dimensionless(self, chi):
        chi = np.asarray(chi, dtype=float)
        if self.omega_k == 0.0:
            return chi.copy()
        root_k = math.sqrt(abs(self.omega_k))
        argument = root_k * chi
        # The series makes the flat limit continuous without cancellation.
        if self.omega_k > 0.0:
            small = 1.0 + argument**2 / 6.0 + argument**4 / 120.0
            with np.errstate(over="raise", invalid="raise"):
                try:
                    direct = np.sinh(argument) / root_k
                except FloatingPointError as exc:
                    raise ValueError(f"{self.key}: transverse distance overflow.") from exc
        else:
            small = 1.0 - argument**2 / 6.0 + argument**4 / 120.0
            direct = np.sin(argument) / root_k
            if np.any(argument >= math.pi):
                raise ValueError(
                    f"{self.key}: distance extends to or beyond the first closed-space "
                    "antipode; this simple observer-distance convention is unsupported."
                )
        return np.where(np.abs(argument) < 1.0e-4, chi * small, direct)

    def observables(self, z):
        z = _nonnegative_z(z)
        a = 1.0 / (1.0 + z)
        integrals = np.array([self._light_integrals(float(x)) for x in z.ravel()])
        lookback = integrals[:, 0].reshape(z.shape) * self.hubble_time_Gyr
        chi = integrals[:, 1].reshape(z.shape)
        dc = self.hubble_distance_Mpc * chi
        dm = self.hubble_distance_Mpc * self._transverse_dimensionless(chi)
        da = dm / (1.0 + z)
        dl = dm * (1.0 + z)
        mu = np.full_like(z, np.nan)
        positive = dl > 0.0
        mu[positive] = 5.0 * np.log10(dl[positive]) + 25.0
        result = {
            "z": z, "a": a, "H_km_s_Mpc": self.H0 * self.E(a),
            "E": self.E(a), "age_Gyr": np.asarray(self.age(a)),
            "lookback_Gyr": lookback, "D_C_Mpc": dc, "D_M_Mpc": dm,
            "D_A_Mpc": da, "D_L_Mpc": dl, "mu_mag": mu, "q": self.q(a),
        }
        result.update(self.fractions(a))
        return result


def default_models(H0=70.0, omega_m=0.3, omega_r=9.0e-5):
    """Illustrative comparisons plus analytic benchmarks, all with the same H0."""
    scenarios = [
        ("lcdm_flat", "Flat ΛCDM", 0.0, -1.0, 0.0),
        ("lcdm_open", "Open ΛCDM", 0.05, -1.0, 0.0),
        ("lcdm_closed", "Closed ΛCDM", -0.05, -1.0, 0.0),
        ("wcdm_flat", "Flat wCDM", 0.0, -0.9, 0.0),
        ("cpl_flat", "Flat CPL", 0.0, -0.9, 0.2),
    ]
    models = [
        Model(key, label, "scenario", H0, omega_m, omega_r, omega_k, w0, wa)
        for key, label, omega_k, w0, wa in scenarios
    ]
    models.extend([
        Model("einstein_de_sitter", "Einstein-de Sitter", "benchmark", H0, 1.0, 0.0, 0.0),
        Model("radiation_only", "Radiation only", "benchmark", H0, 0.0, 1.0, 0.0),
        Model("milne", "Milne", "benchmark", H0, 0.0, 0.0, 1.0),
    ])
    return models


def _roots_in_domain(function, a_min, a_max):
    grid = np.geomspace(a_min, a_max, 800)
    values = np.asarray([function(float(a)) for a in grid])
    if np.all(np.abs(values) < 1.0e-12):
        return []  # An identity (Milne q=0) does not define a unique event.
    roots = []
    for lower, upper, fl, fu in zip(grid[:-1], grid[1:], values[:-1], values[1:]):
        if fl == 0.0:
            root = float(lower)
        elif fl * fu < 0.0:
            root = float(brentq(function, lower, upper, xtol=1.0e-14, rtol=1.0e-12))
        else:
            continue
        if not roots or not math.isclose(root, roots[-1], rel_tol=1.0e-8, abs_tol=1.0e-14):
            roots.append(root)
    if values[-1] == 0.0:
        roots.append(float(grid[-1]))
    return roots


def summary(model, a_min, a_max):
    """Present-day parameters and unique crossings inside the stated a interval.

    A missing event is NaN, including zero or multiple roots in the interval.
    Negative event redshift means the event is in the simulated future.
    """
    if not 0.0 < a_min < a_max:
        raise ValueError("Milestone search requires 0 < a_min < a_max.")
    model.E(np.geomspace(a_min, a_max, 800))
    acceleration_roots = _roots_in_domain(lambda a: float(model.q(a)), a_min, a_max)
    acceleration_roots = [
        a for a in acceleration_roots
        if float(model.q(a * (1.0 - 1.0e-6))) > 0.0
        and float(model.q(a * (1.0 + 1.0e-6))) < 0.0
    ]
    de_roots = []
    if model.omega_m > 0 and model.omega_de > 0:
        def log_ratio(a):
            return (
                math.log(model.omega_m / model.omega_de)
                + 3.0 * (model.w0 + model.wa) * math.log(a)
                - 3.0 * model.wa * (a - 1.0)
            )
        de_roots = _roots_in_domain(log_ratio, a_min, a_max)
    z_rm = math.nan
    if model.omega_r > 0 and model.omega_m > 0:
        a_rm = model.omega_r / model.omega_m
        if a_min <= a_rm <= a_max:
            z_rm = 1.0 / a_rm - 1.0
    return {
        "key": model.key, "label": model.label, "kind": model.kind,
        "H0_km_s_Mpc": model.H0,
        "omega_m0": model.omega_m, "omega_r0": model.omega_r,
        "omega_k0": model.omega_k, "omega_de0": model.omega_de,
        "w0": model.w0, "wa": model.wa,
        "age0_Gyr": model.age(1.0), "q0": float(model.q(1.0)),
        "z_acceleration": 1.0 / acceleration_roots[0] - 1.0 if len(acceleration_roots) == 1 else math.nan,
        "z_radiation_matter_equality": z_rm,
        "z_matter_dark_energy_equality": 1.0 / de_roots[0] - 1.0 if len(de_roots) == 1 else math.nan,
        "acceleration_crossings_in_domain": len(acceleration_roots),
        "matter_dark_energy_crossings_in_domain": len(de_roots),
    }


def validate_models(models, a_samples, z_samples):
    """Return reproducible numerical checks; a failure is never silently ignored.

    Errors are dimensionless (relative or explicitly normalized), except the
    absolute q derivative residual. Analytic checks do not reuse quadrature.
    """
    if not models:
        raise ValueError("At least one model is required for validation.")
    a_grid = _positive_a(a_samples).ravel()
    z_grid = _nonnegative_z(z_samples).ravel()
    if a_grid.size == 0 or z_grid.size == 0:
        raise ValueError("Validation grids must not be empty.")
    a_check = np.unique(np.concatenate((
        np.geomspace(float(a_grid.min()), float(a_grid.max()), 15), [1.0]
    )))
    z_check = np.unique(np.concatenate((
        np.expm1(np.linspace(0.0, math.log1p(float(z_grid.max())), 15)),
        [0.0, 1.0e-4, 0.1, 1.0, 10.0],
    )))
    z_check = z_check[z_check <= max(float(z_grid.max()), 1.0e-4)]
    checks = []
    def record(name, model, error, tolerance, details):
        error = float(error)
        checks.append({
            "check": name, "model": model, "error": error,
            "tolerance": float(tolerance),
            "passed": bool(math.isfinite(error) and error <= tolerance),
            "details": details,
        })
    def max_relative(actual, expected):
        actual, expected = np.asarray(actual), np.asarray(expected)
        scale = np.maximum(np.abs(expected), np.finfo(float).tiny)
        return np.max(np.abs(actual - expected) / scale)

    for model in models:
        fractions = model.fractions(a_check)
        record("friedmann_closure", model.key, np.max(np.abs(sum(fractions.values()) - 1.0)),
               5.0e-13, "Max absolute residual of the normalized Friedmann density sum.")
        record("hubble_normalization", model.key, abs(float(model.E(1.0)) - 1.0),
               5.0e-13, "E(1)=1 with dark-energy density derived from closure.")
        observations = model.observables(z_check)
        duality = observations["D_L_Mpc"] - (1.0 + z_check)**2 * observations["D_A_Mpc"]
        duality_scale = np.maximum(np.abs(observations["D_L_Mpc"]), model.hubble_distance_Mpc)
        record("distance_duality", model.key, np.max(np.abs(duality) / duality_scale),
               5.0e-13, "Max |DL-(1+z)^2 DA| / max(|DL|,c/H0); scale-aware relative residual.")
        age_balance = observations["age_Gyr"] + observations["lookback_Gyr"] - model.age(1.0)
        record("independent_age_lookback_integrals", model.key,
               np.max(np.abs(age_balance)) / model.hubble_time_Gyr,
               5.0e-9, "Direct age and direct lookback quadratures sum to the present age.")
        age_increments = np.diff(model.age(np.sort(a_check)))
        lookback_increments = np.diff(observations["lookback_Gyr"])
        monotonic = max(0.0, -float(age_increments.min(initial=0.0)),
                        -float(lookback_increments.min(initial=0.0))) / model.hubble_time_Gyr
        record("time_monotonicity", model.key, monotonic, 1.0e-13,
               "Age increases with a and lookback increases with z on the expanding branch.")
        h = 1.0e-4
        x = np.log(a_check)
        derivative = (
            np.log(model.E(np.exp(x - 2*h))) - 8*np.log(model.E(np.exp(x - h)))
            + 8*np.log(model.E(np.exp(x + h))) - np.log(model.E(np.exp(x + 2*h)))
        ) / (12*h)
        record("q_finite_difference", model.key,
               np.max(np.abs(model.q(a_check) - (-1.0 - derivative))),
               2.0e-7, "Five-point derivative of ln E with respect to ln a, independent of q formula.")
        small_z = 1.0e-7
        dc_small = float(model.observables(np.array([small_z]))["D_C_Mpc"][0])
        record("nearby_hubble_law", model.key,
               abs(dc_small / (model.hubble_distance_Mpc * small_z) - 1.0),
               5.0e-7, "DC(z)/(c z/H0) approaches 1; finite-z truncation is O(z).")
        errors = []
        for a in [float(a_check.min()), 1.0, float(a_check.max())]:
            normal = model._age_dimensionless(a)
            tighter = model._age_dimensionless(a, rtol=QUAD_RTOL/10, atol=QUAD_ATOL/10)
            errors.append(abs(normal-tighter) / max(abs(tighter), np.finfo(float).tiny))
        for z in [0.1, min(1.0, float(z_grid.max())), float(z_grid.max())]:
            normal = np.array(model._light_integrals(z))
            tighter = np.array(model._light_integrals(z, rtol=QUAD_RTOL/10, atol=QUAD_ATOL/10))
            errors.append(float(np.max(np.abs(normal-tighter) / np.maximum(np.abs(tighter), 1.0e-300))))
        record("quadrature_tolerance_refinement", model.key, max(errors), 5.0e-9,
               "Relative change when quadrature relative and absolute tolerances are reduced tenfold.")

    H0 = models[0].H0
    benchmarks = default_models(H0=H0)[-3:]
    for benchmark in benchmarks:
        if benchmark.key == "einstein_de_sitter":
            age_expected = (2.0/3.0) * a_check**1.5
            e_expected = a_check**(-1.5)
            chi = -2.0 * np.expm1(-0.5 * np.log1p(z_check))
            transverse = chi
        elif benchmark.key == "radiation_only":
            age_expected = 0.5 * a_check**2
            e_expected = a_check**(-2)
            chi = z_check / (1.0 + z_check)
            transverse = chi
        else:
            age_expected = a_check
            e_expected = a_check**(-1)
            chi = np.log1p(z_check)
            # Algebraic form differs from the implementation's sinh(log(1+z)).
            transverse = z_check * (2.0 + z_check) / (2.0 * (1.0 + z_check))
        record("analytic_age", benchmark.key,
               max_relative(benchmark.age(a_check) / benchmark.hubble_time_Gyr, age_expected),
               5.0e-9, "Exact finite-origin age for the single-component benchmark.")
        record("analytic_hubble", benchmark.key, max_relative(benchmark.E(a_check), e_expected),
               5.0e-13, "Exact single-component scaling of H/H0.")
        observables = benchmark.observables(z_check)
        positive = z_check > 0.0
        record("analytic_radial_distance", benchmark.key,
               max_relative(observables["D_C_Mpc"][positive] / benchmark.hubble_distance_Mpc, chi[positive]),
               5.0e-9, "Analytic radial comoving distance for the benchmark.")
        record("analytic_transverse_distance", benchmark.key,
               max_relative(observables["D_M_Mpc"][positive] / benchmark.hubble_distance_Mpc, transverse[positive]),
               5.0e-9, "Analytic transverse distance, including Milne's open geometry.")

    matter_lambda = Model("analytic_flat_matter_lambda", "Matter + Lambda", "benchmark", H0, 0.3, 0.0, 0.0)
    exact_age = 2.0 / (3.0 * math.sqrt(0.7)) * np.arcsinh(math.sqrt(0.7/0.3) * a_check**1.5)
    record("analytic_matter_lambda_age", matter_lambda.key,
           max_relative(matter_lambda.age(a_check) / matter_lambda.hubble_time_Gyr, exact_age),
           5.0e-9, "Exact asinh age for flat matter+Lambda with radiation set to zero.")
    reference = Model("flat_limit", "Flat limit", "benchmark", H0, 0.3, 9.0e-5, 0.0)
    reference_dm = reference.observables(z_check)["D_M_Mpc"]
    for curvature in [-1.0e-8, 1.0e-8]:
        curved = Model("flat_limit", "Flat limit", "benchmark", H0, 0.3, 9.0e-5, curvature)
        dm = curved.observables(z_check)["D_M_Mpc"]
        positive = z_check > 0.0
        record("curvature_flat_limit", f"Omega_k={curvature:+g}",
               max_relative(dm[positive], reference_dm[positive]), 2.0e-7,
               "Distance continuity as signed curvature tends to zero; closure changes Lambda consistently.")
    return checks


# Output, visualization and command-line layer. Appended to the numerical core.

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy


PROJECT_VERSION = "1.0.1"
# Workflow/layout changes do not alter the numerical model or CSV predictions.
OUTPUT_LAYOUT_VERSION = 2
SELECTED_REDSHIFTS = (0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 100.0, 1100.0)
COLORS = ("#154766", "#40879D", "#B75E3A", "#367D65", "#8064A2", "#828A93", "#B79343", "#353F4A")
FIGURE_NAMES = (
    "expansion_history", "hubble_history", "density_evolution",
    "cosmological_distances", "deceleration_parameter", "selected_redshifts",
)
PAPER_FIGURE_NAMES = tuple(f"note_{name}" for name in FIGURE_NAMES[:-1])


def csv_value(value):
    """Use portable decimal-point CSVs; undefined quantities are empty cells."""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".16g") if np.isfinite(value) else ""
    return value


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"Cannot infer columns for empty table: {path}")
        fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(value) for key, value in row.items()})


def array_rows(model, columns):
    for i in range(len(next(iter(columns.values())))):
        yield {"model": model.key, **{key: np.asarray(values)[i] for key, values in columns.items()}}


def history_columns(model, a):
    return {
        "a": a, "z": 1.0 / a - 1.0, "age_Gyr": np.asarray(model.age(a)),
        "H_km_s_Mpc": model.H0 * model.E(a), "E": model.E(a),
        "q": model.q(a), "w_de": model.w0 + model.wa * (1.0 - a),
        **model.fractions(a),
    }


def configure_figures():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.labelsize": 13, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.titlepad": 14,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8D9AA6", "axes.labelcolor": "#263746",
        "text.color": "#263746", "xtick.color": "#526271", "ytick.color": "#526271",
        "grid.color": "#DDE4E9", "grid.alpha": 0.8, "grid.linewidth": 0.65,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False,
        "legend.fontsize": 10.5,
    })


def new_figure(title, subtitle, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(16, 9), dpi=120, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.955, bottom=0.205, top=0.755, wspace=0.25)
    fig.text(0.075, 0.945, "COSMOLOGY  /  MODELING THE UNIVERSE", fontsize=11,
             weight="bold", color="#40879D")
    fig.text(0.075, 0.89, title, fontsize=25, weight="bold", color="#15364D")
    fig.text(0.075, 0.842, subtitle, fontsize=11, color="#526271")
    fig.text(0.075, 0.035, "Osvaldo L. Santos-Pereira  |  Oz: YouTube Research", fontsize=9, color="#667581")
    fig.text(0.955, 0.035, "FLRW simulations · illustrative parameters", ha="right", fontsize=9, color="#667581")
    for ax in axes.flat:
        ax.grid(True, which="major")
        ax.set_axisbelow(True)
    return fig, list(axes.flat)


def save_figure(fig, output, name):
    """Export each figure as a PNG at exactly 1920×1080 pixels."""
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=120)
    plt.close(fig)


def legend_below(fig, ax, ncol=4):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.075),
               ncol=ncol, columnspacing=1.8, handlelength=2.8)


def latex_number(value):
    if value == 0 or 1e-3 <= abs(value) < 1e4:
        return f"{value:g}"
    exponent = math.floor(math.log10(abs(value)))
    return rf"{value / 10**exponent:g}\times10^{{{exponent}}}"


def build_figures(models, observations, histories, selections, output):
    configure_figures()
    baseline = models[0]
    bobs = observations[baseline.key]
    bhist = histories[baseline.key]
    scenarios = [(i, m) for i, m in enumerate(models) if m.kind == "scenario"]
    parameter_caption = (
        rf"Baseline: $H_0={baseline.H0:g}$ km s$^{{-1}}$ Mpc$^{{-1}}$, "
        rf"$\Omega_{{m0}}={baseline.omega_m:g}$, $\Omega_{{r0}}={latex_number(baseline.omega_r)}$, "
        rf"$\Omega_{{\Lambda0}}={baseline.omega_de:.6g}$; $a_0=1$."
    )

    fig, axes = new_figure("The expansion history", parameter_caption, panels=2)
    for i, model in enumerate(models):
        h = histories[model.key]
        kwargs = {"color": COLORS[i], "lw": 2.7 if i == 0 else 1.9,
                  "ls": "-" if model.kind == "scenario" else ("--", "-.", ":")[i - 5],
                  "label": model.label}
        axes[0].plot(h["age_Gyr"], h["a"], **kwargs)
        early = h["a"] <= 0.1
        axes[1].loglog(h["age_Gyr"][early], h["a"][early], **kwargs)
    axes[0].axhline(1.0, color="#9FAAB3", lw=1, ls=":")
    axes[0].set(xlabel="Cosmic age [Gyr]", ylabel="Scale factor a", title="Past and finite future extrapolation", ylim=(0, bhist["a"][-1]))
    axes[1].set(xlabel="Cosmic age [Gyr]", ylabel="Scale factor a", title="Early expansion: logarithmic scales")
    legend_below(fig, axes[0], ncol=4)
    save_figure(fig, output, "expansion_history")

    fig, axes = new_figure("Expansion rate and model dependence", parameter_caption, panels=2)
    z = bobs["z"]
    recent = z <= min(10.0, z[-1])
    for i, model in scenarios:
        d = observations[model.key]
        axes[0].plot(z[recent], d["H_km_s_Mpc"][recent], color=COLORS[i], label=model.label, lw=2.4)
        axes[1].plot(z[recent], 100.0 * (d["H_km_s_Mpc"][recent] / bobs["H_km_s_Mpc"][recent] - 1),
                     color=COLORS[i], lw=2.4)
    axes[0].set(xlabel="Redshift z", ylabel=r"H(z) [km s$^{-1}$ Mpc$^{-1}$]", title="Hubble parameter")
    axes[1].axhline(0, color="#9FAAB3", lw=1)
    axes[1].set(xlabel="Redshift z", ylabel=r"100 × [H(z) / H$_{\rm baseline}$(z) − 1] [%]", title="Fractional departure from flat ΛCDM")
    legend_below(fig, axes[0], ncol=3)
    save_figure(fig, output, "hubble_history")

    fig, axes = new_figure("Radiation, matter and dark energy", parameter_caption)
    ax = axes[0]
    for key, label, color in (("omega_r", "Radiation", "#B79343"), ("omega_m", "Matter", "#154766"),
                              ("omega_de", "Dark energy", "#8064A2")):
        ax.semilogx(bhist["a"], bhist[key], lw=3, color=color, label=label)
    if bhist["a"][-1] > 1:
        ax.axvspan(1, bhist["a"][-1], color="#F0F4F7", zorder=-1)
    ax.axvline(1.0, color="#9FAAB3", ls=":", lw=1.2, label="Present epoch: a = 1")
    ax.set(xlabel="Scale factor a (logarithmic scale)", ylabel=r"Density fraction $\Omega_i(a)$",
           title="Flat ΛCDM baseline", xlim=(bhist["a"][0], bhist["a"][-1]), ylim=(-0.025, 1.025))
    legend_below(fig, ax, ncol=4)
    save_figure(fig, output, "density_evolution")

    fig, axes = new_figure("Cosmological distance measures", parameter_caption, panels=2)
    positive = z > 0
    # D_C and D_M coincide for this flat baseline; draw D_M with a distinct dashed line.
    for key, label, color, style in (
        ("D_C_Mpc", r"Radial comoving $D_C$", "#154766", "-"),
        ("D_M_Mpc", r"Transverse comoving $D_M$", "#40879D", "--"),
        ("D_A_Mpc", r"Angular diameter $D_A$", "#367D65", "-"),
        ("D_L_Mpc", r"Luminosity $D_L$", "#B75E3A", "-"),
    ):
        axes[0].loglog(z[positive], bobs[key][positive], color=color, ls=style, lw=2.5, label=label)
    nearby = (z > 0) & (z <= min(5.0, z[-1]))
    for i, model in scenarios:
        d = observations[model.key]
        axes[1].plot(z[nearby], 100.0 * (d["D_L_Mpc"][nearby] / bobs["D_L_Mpc"][nearby] - 1),
                     color=COLORS[i], lw=2.3, label=model.label)
    axes[0].set(xlabel="Redshift z (logarithmic scale)", ylabel="Distance [Mpc]", title=r"Flat baseline: $D_C = D_M$")
    axes[0].legend(loc="best", fontsize=10)
    axes[1].axhline(0, color="#9FAAB3", lw=1)
    axes[1].set(xlabel="Redshift z", ylabel=r"100 × [D$_L$ / D$_{L,\rm baseline}$ − 1] [%]", title="Luminosity-distance model dependence")
    legend_below(fig, axes[1], ncol=3)
    save_figure(fig, output, "cosmological_distances")

    fig, axes = new_figure("From deceleration to acceleration", parameter_caption)
    ax = axes[0]
    recent = z <= min(5.0, z[-1])
    for i, model in scenarios:
        ax.plot(z[recent], observations[model.key]["q"][recent], color=COLORS[i], lw=2.6, label=model.label)
    ax.axhline(0, color="#526271", lw=1.3, ls="--")
    ylo, yhi = ax.get_ylim()
    if ylo < 0:
        ax.axhspan(ylo, 0, color="#F0F4F7", zorder=-1)
    ax.text(0.02, 0.05, "q < 0: accelerated expansion", transform=ax.transAxes, color="#526271", fontsize=11)
    ax.set(xlabel="Redshift z", ylabel="Deceleration parameter q(z)", title="Illustrative expansion scenarios", ylim=(ylo, yhi))
    legend_below(fig, ax, ncol=3)
    save_figure(fig, output, "deceleration_parameter")

    fig, axes = new_figure("The numerical results at a glance", parameter_caption)
    ax = axes[0]
    ax.axis("off")
    records = selections[baseline.key]
    headers = ["Redshift z", "H(z)\n[km/s/Mpc]", "Age\n[Gyr]", "Lookback\n[Gyr]", "$D_C$\n[Mpc]", "$D_A$\n[Mpc]", "$D_L$\n[Mpc]"]
    cells = [[format(float(records["z"][i]), ".4g"),
              format(float(records["H_km_s_Mpc"][i]), ".6g"),
              format(float(records["age_Gyr"][i]), ".6g"),
              format(float(records["lookback_Gyr"][i]), ".6g"),
              format(float(records["D_C_Mpc"][i]), ".6g"),
              format(float(records["D_A_Mpc"][i]), ".6g"),
              format(float(records["D_L_Mpc"][i]), ".6g")]
             for i in range(len(records["z"]))]
    table = ax.table(cellText=cells, colLabels=headers, loc="center", cellLoc="right", colLoc="center", bbox=[0, -0.01, 1, 1.04])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.5)
        cell.set_edgecolor("#DBE4EA")
        if row == 0:
            cell.set_facecolor("#15364D")
            cell.set_text_props(color="white", weight="bold")
            cell.set_height(cell.get_height() * 1.4)
        else:
            cell.set_facecolor("#F1F5F8" if row % 2 == 0 else "white")
    fig.text(0.085, 0.125, "Flat ΛCDM baseline. Values rounded for display; CSV tables retain 16 significant digits.", fontsize=11)
    fig.text(0.085, 0.087, "Model predictions for chosen parameters. No observational data or uncertainty estimates are included.", fontsize=10, color="#526271")
    save_figure(fig, output, "selected_redshifts")


def make_data_dictionary(table_rows):
    fields = {
        "model": ("text", "Preset identifier; join to model_summary.csv using key."),
        "key": ("text", "Unique preset identifier."),
        "label": ("text", "Readable model name."),
        "kind": ("text", "Illustrative scenario or analytic benchmark."),
        "z": ("1", "Redshift z=1/a-1; negative values occur only in the future history table."),
        "a": ("1", "Scale factor with a=1 at the present epoch."),
        "H_km_s_Mpc": ("km s^-1 Mpc^-1", "Expansion rate H(a)=H0 E(a)."),
        "H0_km_s_Mpc": ("km s^-1 Mpc^-1", "Chosen present expansion rate."),
        "E": ("1", "Dimensionless expansion rate H/H0."),
        "age_Gyr": ("Gyr", "Cosmic time since a=0, integrated from zero, not the grid cutoff; Milne origin is a coordinate boundary."),
        "age0_Gyr": ("Gyr", "Present cosmic time at a=1."),
        "lookback_Gyr": ("Gyr", "Positive elapsed time between emission and the present for z>=0."),
        "D_C_Mpc": ("Mpc", "Line-of-sight comoving distance."),
        "D_M_Mpc": ("Mpc", "Transverse comoving distance with the appropriate curvature mapping."),
        "D_A_Mpc": ("Mpc", "Angular-diameter distance D_M/(1+z)."),
        "D_L_Mpc": ("Mpc", "Luminosity distance (1+z) D_M."),
        "mu_mag": ("mag", "Distance modulus 5 log10(D_L/Mpc)+25; undefined at z=0 (empty cell)."),
        "q": ("1", "Deceleration parameter -a a_ddot/a_dot^2; q<0 is acceleration."),
        "q0": ("1", "Present deceleration parameter."),
        "w_de": ("1", "CPL dark-energy equation of state w0+wa(1-a); inert when omega_de0=0."),
        "w0": ("1", "Present CPL equation-of-state coefficient; inert if omega_de0=0."),
        "wa": ("1", "CPL time-variation coefficient; inert if omega_de0=0."),
        "z_acceleration": ("1", "Redshift of a unique deceleration-to-acceleration crossing within the history interval; empty when absent or ambiguous."),
        "z_radiation_matter_equality": ("1", "Redshift where radiation and matter densities agree, if both nonzero and within the history interval."),
        "z_matter_dark_energy_equality": ("1", "Redshift of a unique matter/dark-energy density equality in the history interval; empty if absent or ambiguous."),
        "acceleration_crossings_in_domain": ("count", "Number of deceleration-to-acceleration sign crossings in the scale-factor history interval."),
        "matter_dark_energy_crossings_in_domain": ("count", "Number of matter/dark-energy equality crossings in the scale-factor history interval."),
        "check": ("text", "Name of the numerical validation."),
        "error": ("see details", "Measured residual or relative error; see each check's details for normalization."),
        "tolerance": ("same as error", "Numerical acceptance threshold, not observational uncertainty."),
        "passed": ("boolean", "true when the validation passes; false causes a nonzero script exit."),
        "details": ("text", "Definition, normalization and interpretation of the validation residual."),
    }
    for component, explanation in (("r", "radiation"), ("m", "pressureless matter"),
                                    ("k", "effective curvature contribution; may be negative, not material energy"),
                                    ("de", "dark energy")):
        fields[f"omega_{component}"] = ("1", f"Fractional {explanation} contribution to E(a)^2 at the given epoch.")
        fields[f"omega_{component}0"] = ("1", f"Present {explanation} parameter. Curvature-inclusive fractions sum to one.")
    rows = []
    for table_name, rows_for_table in table_rows.items():
        if not rows_for_table:
            continue
        for field in rows_for_table[0]:
            if field not in fields:
                raise ValueError(f"Missing data-dictionary definition: {table_name}/{field}")
            unit, definition = fields[field]
            rows.append({"table": table_name, "column": field, "unit": unit, "definition": definition,
                         "missing_value": "empty cell; undefined or not applicable" if field.startswith("z_") or field == "mu_mag" else "none"})
    return rows


def markdown_table(headers, rows):
    text = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        text.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(text)


def build_results_markdown(models, selections, summaries, validation, tables, args):
    readme_link = quote(Path(os.path.relpath(
        Path(__file__).resolve().with_name("README.md"), args.output.expanduser().resolve() / "tables"
    )).as_posix(), safe="/")
    b = selections[models[0].key]
    number = lambda value, digits=6: format(float(value), f".{digits}g") if np.isfinite(value) else "—"
    chosen = [[number(b[key][i]) for key in ("z", "H_km_s_Mpc", "age_Gyr", "lookback_Gyr", "D_C_Mpc", "D_A_Mpc", "D_L_Mpc")]
              for i in range(len(b["z"]))]
    summary_values = [[row["label"], row["kind"], number(row["age0_Gyr"], 8), number(row["q0"]),
                       number(row["z_acceleration"])] for row in summaries]
    result = [
        "# Simulation results", "",
        "Generated by `simulate_universe.py`. These tables are deterministic FLRW predictions for the listed input parameters; they are not measured data or fitted estimates.", "",
        "## Present epoch and acceleration", "",
        markdown_table(["Model", "Role", "Age [Gyr]", "q0", "Acceleration redshift"], summary_values), "",
        "All present density parameters and equation-of-state coefficients are recorded in [model_summary.csv](model_summary.csv). Transition searches use the scale-factor history interval; an empty cell means no unique applicable crossing in that interval.", "",
        "## Flat ΛCDM baseline: selected redshifts", "",
        markdown_table(["z", "H [km/s/Mpc]", "Age [Gyr]", "Lookback [Gyr]", "D_C [Mpc]", "D_A [Mpc]", "D_L [Mpc]"], chosen), "",
        "The displayed values are rounded; CSVs retain 16 significant digits. Distance modulus is undefined at z=0 and is an empty CSV cell. Density fractions include the signed geometric curvature term.", "",
        "## Complete data tables", "",
        markdown_table(["File", "Rows", "Content"], [
            [f"[{filename}]({filename})", len(rows), {
                "observables.csv": "All eight presets on the common redshift grid.",
                "expansion_history.csv": "All eight presets on the common scale-factor grid, including finite future evolution.",
                "model_summary.csv": "Parameters, present ages and transition redshifts.",
                "selected_redshifts.csv": "Exact selected redshifts for all eight presets.",
                "validation.csv": "Numerical checks, errors and acceptance thresholds.",
            }[filename]] for filename, rows in tables.items()]), "",
        "See [data_dictionary.csv](data_dictionary.csv) for column definitions and units, and [metadata.json](metadata.json) for grid bounds, package versions, constants, numerical tolerances, both script identities and checksums of all generated tables, this report and eleven figures. Output paths in the metadata are relative to the output root, one directory above this table directory.", "",
        "## Numerical validation", "",
        f"**{sum(bool(row['passed']) for row in validation)}/{len(validation)} checks passed.** The suite includes analytic universes, a closed-form flat matter–Λ age, curvature continuity, the derivative definition of q, and quadrature refinement. Numerical tolerances describe computation accuracy only.", "",
        "## Figures", "",
    ]
    for name in FIGURE_NAMES:
        title = name.replace("_", " ").capitalize()
        result.extend([f"### {title}", "", f"![{title}](../figures/{name}.png)", "",
                       f"[PNG](../figures/{name}.png)", ""])
    result.extend(["### Article figures", "",
                   "The five article figures use the same CSVs and are rendered at 6.6 inches wide and 300 dpi:", ""])
    result.extend([f"- [{name.replace('note_', '').replace('_', ' ').capitalize()}](../figures/{name}.png)"
                   for name in PAPER_FIGURE_NAMES])
    result.append("")
    result.extend(["## Scope", "",
                   "Radiation is an effective massless component. The calculation describes homogeneous FLRW expansion; it does not model perturbations, recombination, massive-neutrino transitions or observational likelihoods. Future CPL evolution is a finite phenomenological extrapolation. Milne is an empty-universe benchmark whose a=0 boundary is a coordinate boundary.", "",
                   f"The [project README]({readme_link}) links to the scientific note with equations, interpretation and references. The note's prose and numerical tables describe its documented reference run; regenerating these assets does not revise or compile the note.", ""])
    return "\n".join(result)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run a reproducible FLRW simulation suite and generate CSV tables and figures.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent, help="Output directory; default: the project root containing this script.")
    parser.add_argument("--samples", type=int, default=600, help="Base grid size; selected redshifts and a=1 are added exactly.")
    parser.add_argument("--z-max", type=float, default=1100.0, help="Largest nonnegative observed redshift (default: 1100).")
    parser.add_argument("--a-min", type=float, default=1e-6, help="Smallest scale factor in the history grid (default: 1e-6).")
    parser.add_argument("--a-max", type=float, default=2.0, help="Largest scale factor in the history grid (default: 2).")
    parser.add_argument("--H0", type=float, default=70.0, help="H0 in km/s/Mpc for all presets.")
    parser.add_argument("--omega-m", type=float, default=0.3, help="Present matter fraction in the five scenarios.")
    parser.add_argument("--omega-r", type=float, default=9e-5, help="Present effective massless radiation fraction in the five scenarios.")
    parser.add_argument("--check-only", action="store_true", help="Run validation and print the result without writing assets.")
    args = parser.parse_args(argv)
    for name in ("z_max", "a_min", "a_max", "H0", "omega_m", "omega_r"):
        if not np.isfinite(getattr(args, name)):
            parser.error(f"--{name.replace('_', '-')} must be finite")
    if args.samples < 50:
        parser.error("--samples must be at least 50")
    if not 0 < args.z_max <= 1e6:
        parser.error("--z-max must be in (0, 1e6]")
    if not 1e-10 <= args.a_min < 0.1 or not 1 <= args.a_max <= 3:
        parser.error("Require 1e-10 <= --a-min < 0.1 and 1 <= --a-max <= 3 for this first version")
    if args.H0 <= 0 or args.omega_m <= 0 or args.omega_r < 0:
        parser.error("Require --H0 > 0, --omega-m > 0, and --omega-r >= 0")
    if args.omega_m + args.omega_r >= 0.95:
        parser.error("Require omega_m + omega_r < 0.95 so all five scenarios have positive dark energy")
    return args


def main(argv=None):
    args = parse_args(argv)
    models = default_models(H0=args.H0, omega_m=args.omega_m, omega_r=args.omega_r)
    selected_z = np.asarray([x for x in SELECTED_REDSHIFTS if x <= args.z_max])
    selected_z = np.unique(np.append(selected_z, args.z_max))
    # Mixed grids resolve nearby distances as well as the early universe.
    z_grid = np.unique(np.concatenate((
        np.linspace(0.0, min(5.0, args.z_max), args.samples // 2),
        np.geomspace(min(1e-4, args.z_max), args.z_max, args.samples - args.samples // 2),
        selected_z,
    )))
    a_grid = np.unique(np.concatenate((np.geomspace(args.a_min, args.a_max, args.samples), [1.0])))
    for model in models:
        model.E(a_grid)
        model.E(1 / (1 + z_grid))
    print("Validating the FLRW calculation...", flush=True)
    validation = validate_models(models, a_grid, z_grid)
    failures = [row for row in validation if not row["passed"]]
    print(f"Numerical validation: {len(validation) - len(failures)}/{len(validation)} passed.", flush=True)
    if failures:
        for row in failures:
            print(f"FAIL {row['model']} / {row['check']}: {row['error']} > {row['tolerance']}", file=sys.stderr)
        return 1
    if args.check_only:
        return 0
    observations, histories, selections, summaries = {}, {}, {}, []
    for model in models:
        print(f"Simulating {model.label}...", flush=True)
        observations[model.key] = model.observables(z_grid)
        histories[model.key] = history_columns(model, a_grid)
        # Selected redshifts are exact members of the grid, not interpolated values.
        indices = np.searchsorted(z_grid, selected_z)
        selections[model.key] = {key: np.asarray(value)[indices] for key, value in observations[model.key].items()}
        summaries.append(summary(model, args.a_min, args.a_max))
    tables = {
        "observables.csv": [row for m in models for row in array_rows(m, observations[m.key])],
        "expansion_history.csv": [row for m in models for row in array_rows(m, histories[m.key])],
        "model_summary.csv": summaries,
        "selected_redshifts.csv": [row for m in models for row in array_rows(m, selections[m.key])],
        "validation.csv": validation,
    }
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(output / "tables" / name, rows)
    write_csv(output / "tables" / "data_dictionary.csv", make_data_dictionary(tables))
    print("Rendering six presentation PNG figures...", flush=True)
    build_figures(models, observations, histories, selections, output)
    paper_figure_script = Path(__file__).resolve().parent / "paper" / "build_note_figures.py"
    print("Rendering five article PNG figures from the CSV tables...", flush=True)
    subprocess.run([sys.executable, str(paper_figure_script), "--project", str(output)], check=True)
    (output / "tables" / "README.md").write_text(build_results_markdown(models, selections, summaries, validation, tables, args), encoding="utf-8")
    metadata = {
        "project": "Modeling the Universe", "version": PROJECT_VERSION,
        "output_layout_version": OUTPUT_LAYOUT_VERSION,
        "output_path_base": "Output root: the parent of the tables/ directory containing this metadata file. Applies to file_sha256 keys, validation.details and paper_figure_script.input_tables.",
        "source_path_base": "Directory containing simulate_universe.py, independent of --output. Applies to script.filename and paper_figure_script.filename; source scripts are not copied into custom output directories.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.system(),
        "packages": {"numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "parameters": {key: value for key, value in vars(args).items() if key not in ("output", "check_only")},
        "units": {"time": "Gyr", "distance": "Mpc", "H": "km s^-1 Mpc^-1", "mu": "mag"},
        "constants": {"c_km_s": C_KM_S, "Mpc_km": MPC_KM, "Gyr_s": GYR_S},
        "numerical_integration": {"method": "SciPy quad / QUADPACK", "relative_tolerance": QUAD_RTOL,
                                  "absolute_tolerance": QUAD_ATOL, "subinterval_limit": QUAD_LIMIT,
                                  "age_variable": "Scaled a/a_target on [0,1]; dimensionless integral of order unity",
                                  "light_integral_variable": "u=ln(1+z)", "convergence_warnings": "fatal"},
        "redshift_grid": {"min": float(z_grid[0]), "max": float(z_grid[-1]), "points_per_model": len(z_grid)},
        "history_grid": {"a_min": args.a_min, "a_max": args.a_max, "points_per_model": len(a_grid)},
        "selected_redshifts": selected_z.tolist(),
        "script": {"filename": Path(__file__).name, "sha256": file_sha256(Path(__file__))},
        "paper_figure_script": {"filename": "paper/build_note_figures.py", "sha256": file_sha256(paper_figure_script),
                                "input_tables": ["tables/expansion_history.csv", "tables/observables.csv"],
                                "additional_cosmological_integrations": False},
        "csv_format": {"encoding": "UTF-8", "delimiter": ",", "decimal_mark": ".", "float_significant_digits": 16, "missing_value": "empty cell"},
        "validation": {"passed": len(validation), "failed": 0, "details": "tables/validation.csv"},
        "figure_dimensions": {"formats": ["PNG"], "presentation": {"count": 6, "PNG_pixels": [1920, 1080]},
                              "article": {"count": 5, "width_inches": 6.6, "dpi": 300}},
        "assumptions": ["Homogeneous FLRW expansion in general relativity.", "Illustrative fixed parameters; no observational likelihood or parameter inference.",
                        "Radiation is an effective massless component; no massive-neutrino transition.", "CPL future extrapolation is limited to the chosen finite scale-factor interval.",
                        "Independent adaptive quadrature: increasing output samples changes plot sampling, not quadrature tolerance."],
        "file_sha256": {},
    }
    # The manifest covers only files generated by this run; unrelated output files are untouched.
    generated_paths = [output / "tables" / name for name in tables]
    generated_paths += [output / "tables" / "data_dictionary.csv", output / "tables" / "README.md"]
    generated_paths += [output / "figures" / f"{name}.png" for name in (*FIGURE_NAMES, *PAPER_FIGURE_NAMES)]
    metadata["file_sha256"] = {str(path.relative_to(output)): file_sha256(path) for path in sorted(generated_paths)}
    (output / "tables" / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Complete: {output}")
    print(f"Baseline age: {summaries[0]['age0_Gyr']:.10f} Gyr; q0 = {summaries[0]['q0']:.8f}")
    print(f"CSV rows: {len(tables['observables.csv'])} observables; {len(tables['expansion_history.csv'])} history; {len(tables['selected_redshifts.csv'])} selected redshifts.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FloatingPointError, RuntimeError, IntegrationWarning, subprocess.CalledProcessError) as exc:
        print(f"Simulation aborted: {exc}", file=sys.stderr)
        raise SystemExit(1)
