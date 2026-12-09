#!/usr/bin/env python3
"""Plot a Gaia along-scan astrometric orbit from PyORBIT get_results products.

The script uses the posterior samples written by ``pyorbit_results`` and the
orbit-specific file written in ``model_files/``, ``MAP_model_files/`` or
``sampleMED_model_files/``.  It produces a three-panel figure:

* sky-projected reflex orbit: Delta(alpha*) versus Delta(delta);
* Delta(alpha*) versus time;
* Delta(delta) versus time.

Because Gaia epoch astrometry supplies an along-scan (AL) coordinate rather
than an independent two-dimensional position, the black sky-plane points are
model-conditioned pseudo-points.  For every epoch, the across-scan coordinate
is taken from the central orbit and the measured AL residual is imposed exactly.
The black segments in the sky-plane panel show the AL uncertainty direction.

Expected PyORBIT products
-------------------------
Run get_results with both planet and sampler samples enabled, for example::

    pyorbit_results emcee config.yaml -wp True -ws True -w True

The plot directory should then contain::

    all_samples/
    planet_samples/                 # optional; derived values are preferred
    model_files/
    MAP_model_files/
    sampleMED_model_files/

For the default Gaia model names, a typical invocation is::

    python plot_gaia_astrometric_orbit.py \
        --plot-dir ./gaia4_astrometry/emcee_plot \
        --data ./gaia4_al_pyorbit.dat \
        --results-log ./gaia4_getresults.log \
        --dataset gaia4_epoch_astrometry \
        --planet b \
        --orbit-model gaia_astrometric_orbit_b \
        --central map \
        --output ./gaia4_astrometric_orbit.png

The orbital convention matches the Gaia DR4 PyORBIT module distributed with
this project:

* east = Delta(alpha*), north = Delta(delta);
* Omega is measured from north through east;
* ``omega`` is the planet's argument of periastron;
* the explicit minus sign converts the planet relative orbit to the stellar
  reflex orbit;
* M0(Tref) = mean_long - omega - Omega.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

DAYS_PER_JULIAN_YEAR = 365.25
M_EARTH_PER_M_SUN = 332946.0487


@dataclass
class PosteriorSamples:
    """Aligned posterior samples needed by the astrometric orbit."""

    P: np.ndarray
    mean_long: np.ndarray
    inclination: np.ndarray
    Omega: np.ndarray
    eccentricity: np.ndarray
    omega: np.ndarray
    planet_mass_earth: np.ndarray
    stellar_mass_solar: np.ndarray
    parallax_mas: np.ndarray
    log_probability: Optional[np.ndarray]

    @property
    def size(self) -> int:
        return int(self.P.size)


@dataclass
class OrbitParameters:
    """One physically consistent parameter vector."""

    P: float
    mean_long: float
    inclination: float
    Omega: float
    eccentricity: float
    omega: float
    planet_mass_earth: float
    stellar_mass_solar: float
    parallax_mas: float


def _read_vector(path: Path) -> np.ndarray:
    values = np.asarray(np.loadtxt(path), dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError(f"Empty posterior sample file: {path}")
    return values


def _find_single_file(directory: Path, suffix: str) -> Optional[Path]:
    """Find a sample file by its parameter-name suffix.

    ``all_samples`` files normally have an integer prefix, for example
    ``5_b_P.dat``.  The suffix search also accepts files without the prefix.
    """
    candidates = sorted(directory.glob(f"*{suffix}.dat"))
    exact = directory / f"{suffix}.dat"
    if exact.exists():
        return exact
    if not candidates:
        return None
    if len(candidates) > 1:
        # Prefer a basename ending exactly in _<suffix>.dat.
        preferred = [p for p in candidates if p.name.endswith(f"_{suffix}.dat")]
        if len(preferred) == 1:
            return preferred[0]
        raise RuntimeError(
            f"More than one sample file matches '{suffix}' in {directory}: "
            + ", ".join(p.name for p in candidates)
        )
    return candidates[0]


def _load_required(directory: Path, suffix: str) -> np.ndarray:
    path = _find_single_file(directory, suffix)
    if path is None:
        raise FileNotFoundError(
            f"Cannot find a posterior file ending in '{suffix}.dat' in {directory}"
        )
    return _read_vector(path)


def _load_optional(directory: Path, suffix: str) -> Optional[np.ndarray]:
    path = _find_single_file(directory, suffix)
    return None if path is None else _read_vector(path)


def _check_aligned(arrays: Dict[str, np.ndarray]) -> None:
    lengths = {key: value.size for key, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        text = ", ".join(f"{key}={length}" for key, length in lengths.items())
        raise ValueError(f"Posterior files are not aligned: {text}")


def load_posterior_samples(plot_dir: Path, planet: str) -> PosteriorSamples:
    """Load aligned samples written by PyORBIT get_results.

    Derived planet samples are used when available.  Otherwise eccentricity,
    omega and the physical planet mass are reconstructed from the sampler
    variables in ``all_samples``.
    """
    all_dir = plot_dir / "all_samples"
    planet_dir = plot_dir / "planet_samples"
    if not all_dir.is_dir():
        raise FileNotFoundError(
            f"Missing {all_dir}. Run pyorbit_results with '-ws True'."
        )

    P = _load_required(all_dir, f"{planet}_P")
    mean_long = _load_required(all_dir, f"{planet}_mean_long")
    inclination = _load_required(all_dir, f"{planet}_i")
    Omega = _load_required(all_dir, f"{planet}_Omega")
    stellar_mass = _load_required(all_dir, "star_parameters_mass")
    parallax = _load_required(all_dir, "star_parameters_parallax")

    e = None
    omega = None
    mass_earth = None
    if planet_dir.is_dir():
        e = _load_optional(planet_dir, f"{planet}_e")
        omega = _load_optional(planet_dir, f"{planet}_omega")
        mass_earth = _load_optional(planet_dir, f"{planet}_M_Me")

    if e is None or omega is None:
        sre_coso = _load_optional(all_dir, f"{planet}_sre_coso")
        sre_sino = _load_optional(all_dir, f"{planet}_sre_sino")
        if sre_coso is not None and sre_sino is not None:
            e = sre_coso**2 + sre_sino**2
            omega = np.rad2deg(np.arctan2(sre_sino, sre_coso))
        else:
            e_coso = _load_optional(all_dir, f"{planet}_e_coso")
            e_sino = _load_optional(all_dir, f"{planet}_e_sino")
            if e_coso is None or e_sino is None:
                raise FileNotFoundError(
                    "Cannot reconstruct e and omega. Expected either derived "
                    "planet samples or Eastman/Ford sampler variables."
                )
            e = np.hypot(e_coso, e_sino)
            omega = np.rad2deg(np.arctan2(e_sino, e_coso))

    if mass_earth is None:
        sampled_mass = _load_required(all_dir, f"{planet}_M_Me")
        # In the supplied YAML M_Me is sampled in Log_Base10 space.
        if np.nanmedian(sampled_mass) < 20.0:
            mass_earth = 10.0**sampled_mass
        else:
            mass_earth = sampled_mass

    log_probability = _load_optional(all_dir, "log_likelihood")

    arrays = {
        "P": P,
        "mean_long": mean_long,
        "i": inclination,
        "Omega": Omega,
        "e": e,
        "omega": omega,
        "M_Me": mass_earth,
        "stellar_mass": stellar_mass,
        "parallax": parallax,
    }
    _check_aligned(arrays)
    if log_probability is not None and log_probability.size != P.size:
        raise ValueError(
            "all_samples/log_likelihood.dat is not aligned with the parameter files"
        )

    finite = np.ones(P.size, dtype=bool)
    for value in arrays.values():
        finite &= np.isfinite(value)
    finite &= (P > 0.0) & (e >= 0.0) & (e < 1.0)
    finite &= (stellar_mass > 0.0) & (parallax > 0.0) & (mass_earth >= 0.0)
    if log_probability is not None:
        finite &= np.isfinite(log_probability)

    if not np.any(finite):
        raise ValueError("No finite and physically valid posterior samples were found")

    return PosteriorSamples(
        P=P[finite],
        mean_long=mean_long[finite],
        inclination=inclination[finite],
        Omega=Omega[finite],
        eccentricity=e[finite],
        omega=omega[finite],
        planet_mass_earth=mass_earth[finite],
        stellar_mass_solar=stellar_mass[finite],
        parallax_mas=parallax[finite],
        log_probability=None if log_probability is None else log_probability[finite],
    )


def parse_tref(results_log: Path) -> float:
    text = results_log.read_text(encoding="utf-8", errors="replace")
    matches = re.findall(r"Reference Time Tref:\s*([+\-0-9.eE]+)", text)
    if not matches:
        raise ValueError(f"Cannot find 'Reference Time Tref' in {results_log}")
    return float(matches[-1])


def _structured_column(data: np.ndarray, aliases: Sequence[str]) -> np.ndarray:
    names = data.dtype.names or ()
    lookup = {name.lower(): name for name in names}
    for alias in aliases:
        if alias.lower() in lookup:
            return np.asarray(data[lookup[alias.lower()]], dtype=float)
    raise KeyError(
        f"None of the columns {list(aliases)} is present. Available columns: {list(names)}"
    )


def _optional_structured_column(
    data: np.ndarray, aliases: Sequence[str]
) -> Optional[np.ndarray]:
    try:
        return _structured_column(data, aliases)
    except KeyError:
        return None


def read_input_data(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, names=True, dtype=None, encoding=None)
    if data.dtype.names is None:
        raise ValueError(f"Input data are not a named-column table: {path}")
    return np.atleast_1d(data)


def read_model_file(path: Path) -> np.ndarray:
    data = np.genfromtxt(path, names=True, dtype=None, encoding=None)
    if data.dtype.names is None:
        raise ValueError(f"Model file is not a named-column table: {path}")
    return np.atleast_1d(data)


def locate_model_file(
    plot_dir: Path,
    dataset: str,
    orbit_model: str,
    central: str,
    explicit: Optional[Path],
) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(explicit)
        return explicit

    directory_name = {
        "map": "MAP_model_files",
        "samplemed": "sampleMED_model_files",
        "median": "model_files",
    }[central]
    candidate = plot_dir / directory_name / f"{dataset}_{orbit_model}_ b.dat"
    if candidate.exists():
        return candidate

    fallback = plot_dir / "model_files" / f"{dataset}_{orbit_model}_b.dat"
    if fallback.exists():
        print(
            f"WARNING: {candidate} is missing; using {fallback}. The black AL "
            "constraints may refer to a different central solution.",
            file=sys.stderr,
        )
        return fallback

    raise FileNotFoundError(
        f"Cannot find orbit model file. Tried {candidate} and {fallback}"
    )


def choose_central_index(samples: PosteriorSamples, mode: str) -> int:
    if mode == "map":
        if samples.log_probability is None:
            print(
                "WARNING: log-probability samples are unavailable; using the "
                "sample closest to the coordinate-wise medians.",
                file=sys.stderr,
            )
        else:
            return int(np.nanargmax(samples.log_probability))

    # A physical sample close to all marginal medians is preferable to a
    # coordinate-wise median assembled from different samples.
    vectors = [
        samples.P,
        samples.inclination,
        samples.eccentricity,
        samples.planet_mass_earth,
        samples.stellar_mass_solar,
        samples.parallax_mas,
    ]
    distance = np.zeros(samples.size, dtype=float)
    for values in vectors:
        med = np.nanmedian(values)
        scale = np.nanpercentile(values, 84.135) - np.nanpercentile(values, 15.865)
        scale = max(float(scale), np.finfo(float).eps)
        distance += ((values - med) / scale) ** 2

    for values in (samples.mean_long, samples.Omega, samples.omega):
        med = np.nanmedian(values)
        delta = (values - med + 180.0) % 360.0 - 180.0
        scale = np.nanpercentile(np.abs(delta), 68.27)
        scale = max(float(scale), 1.0e-8)
        distance += (delta / scale) ** 2

    return int(np.nanargmin(distance))


def parameters_at(samples: PosteriorSamples, index: int) -> OrbitParameters:
    return OrbitParameters(
        P=float(samples.P[index]),
        mean_long=float(samples.mean_long[index]),
        inclination=float(samples.inclination[index]),
        Omega=float(samples.Omega[index]),
        eccentricity=float(samples.eccentricity[index]),
        omega=float(samples.omega[index]),
        planet_mass_earth=float(samples.planet_mass_earth[index]),
        stellar_mass_solar=float(samples.stellar_mass_solar[index]),
        parallax_mas=float(samples.parallax_mas[index]),
    )


def solve_kepler(mean_anomaly: np.ndarray, eccentricity: float) -> np.ndarray:
    """Solve E - e sin(E) = M for an elliptic orbit."""
    M = np.mod(np.asarray(mean_anomaly, dtype=float), 2.0 * np.pi)
    E = M.copy() if eccentricity < 0.8 else np.full_like(M, np.pi)
    for _ in range(80):
        f = E - eccentricity * np.sin(E) - M
        fp = 1.0 - eccentricity * np.cos(E)
        step = f / fp
        E -= step
        if np.nanmax(np.abs(step)) < 1.0e-13:
            break
    return E


def stellar_reflex_orbit(
    time_bjd: np.ndarray, parameters: OrbitParameters, tref: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Return east and north reflex displacement in milliarcseconds."""
    e = parameters.eccentricity
    M0 = np.deg2rad(
        parameters.mean_long - parameters.omega - parameters.Omega
    )
    mean_anomaly = M0 + 2.0 * np.pi * (time_bjd - tref) / parameters.P
    E = solve_kepler(mean_anomaly, e)
    X = np.cos(E) - e
    Y = np.sqrt(max(0.0, 1.0 - e * e)) * np.sin(E)

    omega = np.deg2rad(parameters.omega)
    Omega = np.deg2rad(parameters.Omega)
    inclination = np.deg2rad(parameters.inclination)

    sin_Omega = np.sin(Omega)
    cos_Omega = np.cos(Omega)
    sin_omega = np.sin(omega)
    cos_omega = np.cos(omega)
    cos_i = np.cos(inclination)

    east_X = cos_omega * sin_Omega + sin_omega * cos_i * cos_Omega
    east_Y = -sin_omega * sin_Omega + cos_omega * cos_i * cos_Omega
    north_X = cos_omega * cos_Omega - sin_omega * cos_i * sin_Omega
    north_Y = -sin_omega * cos_Omega - cos_omega * cos_i * sin_Omega

    east_planet = east_X * X + east_Y * Y
    north_planet = north_X * X + north_Y * Y

    planet_mass_solar = parameters.planet_mass_earth / M_EARTH_PER_M_SUN
    total_mass = parameters.stellar_mass_solar + planet_mass_solar
    period_year = parameters.P / DAYS_PER_JULIAN_YEAR
    relative_a_au = (total_mass * period_year**2) ** (1.0 / 3.0)
    stellar_a_au = relative_a_au * planet_mass_solar / total_mass
    a_star_mas = stellar_a_au * parameters.parallax_mas

    # omega belongs to the planet; the host-star reflex displacement is opposite.
    east_star = -a_star_mas * east_planet
    north_star = -a_star_mas * north_planet
    return east_star, north_star


def _group_observations(
    time: np.ndarray,
    al_observed: np.ndarray,
    al_model: np.ndarray,
    uncertainty: np.ndarray,
    sin_scan: np.ndarray,
    cos_scan: np.ndarray,
    group_ids: Optional[np.ndarray],
) -> Tuple[np.ndarray, ...]:
    if group_ids is None:
        return time, al_observed, al_model, uncertainty, sin_scan, cos_scan

    group_ids = np.asarray(group_ids)
    unique_ids = np.unique(group_ids)
    output = [[] for _ in range(6)]

    for group_id in unique_ids:
        mask = group_ids == group_id
        sigma = uncertainty[mask]
        valid = np.isfinite(sigma) & (sigma > 0.0)
        if not np.any(valid):
            continue
        indices = np.flatnonzero(mask)[valid]
        weight = 1.0 / uncertainty[indices] ** 2
        weight_sum = np.sum(weight)

        t_g = np.sum(weight * time[indices]) / weight_sum
        obs_g = np.sum(weight * al_observed[indices]) / weight_sum
        model_g = np.sum(weight * al_model[indices]) / weight_sum
        sigma_g = 1.0 / np.sqrt(weight_sum)

        s_g = np.sum(weight * sin_scan[indices]) / weight_sum
        c_g = np.sum(weight * cos_scan[indices]) / weight_sum
        norm = np.hypot(s_g, c_g)
        if norm == 0.0:
            continue
        s_g /= norm
        c_g /= norm

        values = (t_g, obs_g, model_g, sigma_g, s_g, c_g)
        for target, value in zip(output, values):
            target.append(value)

    return tuple(np.asarray(values, dtype=float) for values in output)


def _draw_direction_arrow(ax: plt.Axes, east: np.ndarray, north: np.ndarray) -> None:
    if east.size < 4:
        return
    idx = int(0.78 * (east.size - 2))
    ax.annotate(
        "",
        xy=(east[idx + 1], north[idx + 1]),
        xytext=(east[idx], north[idx]),
        arrowprops=dict(arrowstyle="->", linewidth=1.0, color="black"),
        zorder=20,
    )


def make_plot(args: argparse.Namespace) -> Path:
    plot_dir = Path(args.plot_dir).expanduser().resolve()
    data_path = Path(args.data).expanduser().resolve()
    results_log = None if args.results_log is None else Path(args.results_log).expanduser().resolve()

    if args.tref is not None:
        tref = float(args.tref)
    elif results_log is not None:
        tref = parse_tref(results_log)
    else:
        raise ValueError("Provide either --tref or --results-log")

    samples = load_posterior_samples(plot_dir, args.planet)
    central_index = choose_central_index(samples, args.central)
    central = parameters_at(samples, central_index)

    model_file = locate_model_file(
        plot_dir=plot_dir,
        dataset=args.dataset,
        orbit_model=args.orbit_model,
        central=args.central,
        explicit=None if args.model_file is None else Path(args.model_file).expanduser().resolve(),
    )
    model_data = read_model_file(model_file)
    input_data = read_input_data(data_path)

    time = _structured_column(model_data, ("time", "bjd"))
    al_observed = _structured_column(
        model_data, ("val_compare", "value_compare", "value")
    )
    al_model_file = _structured_column(model_data, ("model",))
    uncertainty = _structured_column(
        model_data, ("val_compare_err", "value_err", "error")
    )
    jitter = _optional_structured_column(model_data, ("jitter",))
    if jitter is not None and args.include_jitter:
        uncertainty = np.sqrt(uncertainty**2 + jitter**2)

    input_time = _structured_column(input_data, ("time", "bjd"))
    scan_angle = _structured_column(
        input_data, (args.scan_angle_column, "scan_angle_deg", "scan_angle")
    )
    if input_time.size != time.size:
        raise ValueError(
            f"Input data have {input_time.size} rows but model file has {time.size} rows"
        )
    if not np.allclose(input_time, time, rtol=0.0, atol=1.0e-6):
        raise ValueError("Times in input data and model file are not aligned")

    psi = np.deg2rad(args.scan_angle_sign * scan_angle + args.scan_angle_offset)
    sin_scan = np.sin(psi)
    cos_scan = np.cos(psi)

    group_ids = None
    if args.group_by.lower() != "none":
        if args.group_by.lower() == "auto":
            for candidate in ("transit_index", "frame", "frame_index", "transit"):
                group_ids = _optional_structured_column(input_data, (candidate,))
                if group_ids is not None:
                    print(f"Grouping CCD observations by '{candidate}'")
                    break
        else:
            group_ids = _structured_column(input_data, (args.group_by,))

    # Validate the orbital convention against PyORBIT before grouping.
    central_east_native, central_north_native = stellar_reflex_orbit(
        time, central, tref
    )
    central_al_native = (
        central_east_native * sin_scan + central_north_native * cos_scan
    )
    mismatch = np.nanmax(np.abs(central_al_native - al_model_file))
    if mismatch > args.model_tolerance:
        print(
            "WARNING: maximum difference between the reconstructed central AL "
            f"orbit and the PyORBIT model file is {mismatch:.6g} mas. Check the "
            "selected central solution, angle convention, model file and sample files.",
            file=sys.stderr,
        )
    else:
        print(
            f"Central-orbit AL validation: max |reconstructed-model_file| = "
            f"{mismatch:.3e} mas"
        )

    (
        time_grouped,
        al_observed_grouped,
        al_model_grouped,
        uncertainty_grouped,
        sin_grouped,
        cos_grouped,
    ) = _group_observations(
        time,
        al_observed,
        al_model_file,
        uncertainty,
        sin_scan,
        cos_scan,
        group_ids,
    )

    if args.span_cycles is None:
        padding = args.padding_cycles * central.P
        t_start = float(np.min(time_grouped) - padding)
        t_end = float(np.max(time_grouped) + padding)
    else:
        midpoint = float(np.median(time_grouped))
        half_span = 0.5 * args.span_cycles * central.P
        t_start = midpoint - half_span
        t_end = midpoint + half_span
    time_grid = np.linspace(t_start, t_end, args.grid_points)

    rng = np.random.default_rng(args.seed)
    draw_count = min(args.n_draws, samples.size)
    draw_indices = rng.choice(samples.size, size=draw_count, replace=False)

    central_east_grid, central_north_grid = stellar_reflex_orbit(
        time_grid, central, tref
    )
    central_east_obs, central_north_obs = stellar_reflex_orbit(
        time_grouped, central, tref
    )
    # Preserve the central model's across-scan coordinate and impose the
    # measured along-scan coordinate. These are not independent 2-D positions.
    al_delta = al_observed_grouped - al_model_grouped
    observed_east = central_east_obs + al_delta * sin_grouped
    observed_north = central_north_obs + al_delta * cos_grouped

    time_zero = tref if args.time_zero is None else float(args.time_zero)
    x_time_grid = time_grid - time_zero
    x_time_obs = time_grouped - time_zero

    fig = plt.figure(figsize=(11.8, 6.4))
    grid = GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=(1.05, 1.25),
        height_ratios=(1.0, 1.0),
        wspace=0.22,
        hspace=0.08,
    )
    ax_orbit = fig.add_subplot(grid[:, 0])
    ax_ra = fig.add_subplot(grid[0, 1])
    ax_dec = fig.add_subplot(grid[1, 1], sharex=ax_ra)

    # Posterior orbit realizations.
    for index in draw_indices:
        params = parameters_at(samples, int(index))
        east_grid, north_grid = stellar_reflex_orbit(time_grid, params, tref)
        ax_orbit.plot(
            east_grid,
            north_grid,
            color=args.posterior_color,
            alpha=args.posterior_alpha,
            linewidth=0.55,
            rasterized=True,
        )
        ax_ra.plot(
            x_time_grid,
            east_grid,
            color=args.posterior_color,
            alpha=args.posterior_alpha,
            linewidth=0.55,
            rasterized=True,
        )
        ax_dec.plot(
            x_time_grid,
            north_grid,
            color=args.posterior_color,
            alpha=args.posterior_alpha,
            linewidth=0.55,
            rasterized=True,
        )

    central_label = args.central.upper() if args.central == "map" else args.central
    ax_orbit.plot(
        central_east_grid,
        central_north_grid,
        color=args.central_color,
        linewidth=1.8,
        label=f"{central_label} orbit",
        zorder=10,
    )
    ax_ra.plot(
        x_time_grid,
        central_east_grid,
        color=args.central_color,
        linewidth=1.8,
        zorder=10,
    )
    ax_dec.plot(
        x_time_grid,
        central_north_grid,
        color=args.central_color,
        linewidth=1.8,
        zorder=10,
    )

    # Gaia AL constraints in the sky plane.
    for east_i, north_i, sigma_i, s_i, c_i in zip(
        observed_east,
        observed_north,
        uncertainty_grouped,
        sin_grouped,
        cos_grouped,
    ):
        ax_orbit.plot(
            [east_i - sigma_i * s_i, east_i + sigma_i * s_i],
            [north_i - sigma_i * c_i, north_i + sigma_i * c_i],
            color="black",
            linewidth=0.75,
            alpha=0.80,
            zorder=14,
        )
    ax_orbit.scatter(
        observed_east,
        observed_north,
        s=10,
        color="black",
        zorder=15,
        label="Gaia AL constraints",
    )

    # Model-conditioned projections into east(t) and north(t).
    ax_ra.errorbar(
        x_time_obs,
        observed_east,
        yerr=uncertainty_grouped * np.abs(sin_grouped),
        fmt="o",
        markersize=3.2,
        color="black",
        ecolor="black",
        elinewidth=0.7,
        capsize=0,
        zorder=20,
        label="Gaia AL constraints",
    )
    ax_dec.errorbar(
        x_time_obs,
        observed_north,
        yerr=uncertainty_grouped * np.abs(cos_grouped),
        fmt="o",
        markersize=3.2,
        color="black",
        ecolor="black",
        elinewidth=0.7,
        capsize=0,
        zorder=20,
    )

    _draw_direction_arrow(ax_orbit, central_east_grid, central_north_grid)

    ax_orbit.set_xlabel(r"$\Delta\alpha^*$ [mas]")
    ax_orbit.set_ylabel(r"$\Delta\delta$ [mas]")
    ax_orbit.set_aspect("equal", adjustable="datalim")
    if not args.keep_ra_direction:
        ax_orbit.invert_xaxis()
    #ax_orbit.legend(loc="best", frameon=True, fontsize=8)

    ax_ra.set_ylabel(r"$\Delta\alpha^*$ [mas]")
    ax_dec.set_ylabel(r"$\Delta\delta$ [mas]")
    ax_dec.set_xlabel(f"BJD - {time_zero:.1f}")
    ax_ra.tick_params(labelbottom=False)
    #ax_ra.legend(loc="best", frameon=True, fontsize=8)

    ax_orbit.text(
        0.02,
        0.98,
        "a)",
        transform=ax_orbit.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )
    ax_ra.text(
        0.02,
        0.95,
        "b)",
        transform=ax_ra.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )
    ax_dec.text(
        0.02,
        0.95,
        "c)",
        transform=ax_dec.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )

    for axis in (ax_orbit, ax_ra, ax_dec):
        axis.tick_params(direction="in", top=True, right=True)

    fig.suptitle(args.title, y=0.99, fontsize=11)
#    fig.text(
#        0.995,
#        0.005,
#        "Black points are AL constraints projected with the central-model across-scan coordinate.",
#        ha="right",
#        va="bottom",
#        fontsize=6.8,
#    )

    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    print(f"Posterior samples available: {samples.size}")
    print(f"Posterior orbit realizations plotted: {draw_count}")
    print(f"Central sample index: {central_index}")
    print(f"P = {central.P:.6f} d")
    print(f"e = {central.eccentricity:.6f}")
    print(f"i = {central.inclination:.6f} deg")
    print(f"omega_planet = {central.omega:.6f} deg")
    print(f"Omega = {central.Omega:.6f} deg")
    print(f"Mplanet = {central.planet_mass_earth:.6f} Mearth")
    print(f"Output: {output}")
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot the sky-projected Gaia astrometric orbit from PyORBIT get_results products."
    )
    parser.add_argument(
        "--plot-dir",
        required=True,
        help="PyORBIT get_results plot directory, e.g. OUTPUT/emcee_plot",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Original Gaia PyORBIT input table containing scan_angle_deg",
    )
    parser.add_argument(
        "--results-log",
        help="get_results log used to read Tref when --tref is omitted",
    )
    parser.add_argument("--tref", type=float, help="PyORBIT global reference epoch")
    parser.add_argument(
        "--dataset", default="gaia4_epoch_astrometry", help="PyORBIT dataset name"
    )
    parser.add_argument("--planet", default="b", help="PyORBIT common planet name")
    parser.add_argument(
        "--orbit-model",
        default="gaia_astrometric_orbit_b",
        help="Expanded PyORBIT astrometric-orbit model name",
    )
    parser.add_argument(
        "--model-file",
        help="Explicit orbit model file; overrides automatic model_files selection",
    )
    parser.add_argument(
        "--central",
        choices=("map", "samplemed", "median"),
        default="map",
        help="Central solution and corresponding model_files directory",
    )
    parser.add_argument(
        "--group-by",
        default="auto",
        help="Group CCDs by a data column; use auto, transit_index, frame or none",
    )
    parser.add_argument(
        "--scan-angle-column", default="scan_angle_deg", help="Scan-angle column"
    )
    parser.add_argument(
        "--scan-angle-sign", type=float, default=1.0, help="Scan-angle sign"
    )
    parser.add_argument(
        "--scan-angle-offset",
        type=float,
        default=0.0,
        help="Scan-angle additive offset in degrees",
    )
    parser.add_argument(
        "--include-jitter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add the fitted jitter in quadrature to the displayed AL errors",
    )
    parser.add_argument(
        "--n-draws", type=int, default=300, help="Number of posterior orbit curves"
    )
    parser.add_argument(
        "--grid-points", type=int, default=1400, help="Points in each orbit curve"
    )
    parser.add_argument(
        "--span-cycles",
        type=float,
        help="Plot this many orbital cycles centred on the data median",
    )
    parser.add_argument(
        "--padding-cycles",
        type=float,
        default=0.05,
        help="Time padding on both sides when using the observed time span",
    )
    parser.add_argument(
        "--time-zero", type=float, help="Epoch subtracted from the time-axis labels"
    )
    parser.add_argument(
        "--model-tolerance",
        type=float,
        default=2.0e-3,
        help="Warning threshold for reconstructed versus model-file AL orbit [mas]",
    )
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--dpi", type=int, default=250)
    parser.add_argument(
        "--posterior-color", default="#4C72B0", help="Posterior-curve color"
    )
    parser.add_argument(
        "--posterior-alpha", type=float, default=0.035, help="Posterior-curve alpha"
    )
    parser.add_argument("--central-color", default="#C44E52")
    parser.add_argument(
        "--keep-ra-direction",
        action="store_true",
        help="Do not reverse the Delta(alpha*) axis in the sky-plane panel",
    )
    parser.add_argument(
        "--title", default=" ", help="Figure title"
    )
    parser.add_argument("--output", required=True, help="Output PNG or PDF")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        make_plot(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
