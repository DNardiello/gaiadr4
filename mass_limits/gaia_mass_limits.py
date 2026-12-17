#!/usr/bin/env python3
"""Estimate dark-companion mass limits using Gaia DR4 transit precision and optional epoch astrometry."""
import argparse
import csv
from math import isfinite, sqrt
from pathlib import Path

import numpy as np


SEPARATIONS_AU = (1, 5, 10)
# Ratio of IAU 2015 nominal solar and jovian mass parameters.
MJUP_PER_MSUN = 1.3271244e20 / 1.2668653e17


def positive_number(text):
    value = float(text)
    if not isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def mass_limit(stellar_mass, separation, distance, threshold):
    """Return mass in Jupiter masses and the associated period in years."""
    # The relative orbit subtends a/d arcseconds. The dark companion puts
    # the primary at the mass fraction m/(M + m) of that separation.
    fraction = threshold / 1e6 * distance / separation
    if fraction >= 1:
        return None, None  # No finite mass can reach this angular amplitude.
    companion = stellar_mass * fraction / (1 - fraction)
    period = sqrt(separation ** 3 / (stellar_mass + companion))
    return companion * MJUP_PER_MSUN, period


# Rounded readings of the dashed transit-residual RSE curve in Sahlmann et al.
# (2026), Figs. 5-6. Interpolate in log(scatter) and avoid the edge bins.
G_KNOTS = [2.5, 3, 4, 5, 5.5, 5.7, 6, 6.8, 8.1, 8.6, 9.5, 11, 12.3, 13,
           14, 15, 16, 17, 18, 19, 20]
RSE_UAS = [430, 340, 250, 150, 100, 75, 40, 40, 53, 39, 35, 33, 28, 33,
           50, 82, 130, 220, 395, 720, 1400]

# (mass in solar masses, absolute Gaia G) from the Pecaut & Mamajek dwarf sequence.
DWARFS = [(0.093,14.40), (0.102,14.26), (0.123,13.35), (0.162,12.45),
          (0.184,12.04), (0.23,11.21), (0.27,10.87), (0.37,10.05),
          (0.40,9.67), (0.44,9.29), (0.50,8.82), (0.57,8.16), (0.64,7.57),
          (0.70,6.83), (0.78,6.20), (0.82,5.83), (0.88,5.553), (0.94,5.098),
          (1.00,4.635), (1.06,4.325), (1.13,4.105), (1.18,3.90), (1.25,3.56),
          (1.33,3.26), (1.46,2.89), (1.50,2.69)]


def series_gmag(path):
    with path.open() as stream:
        header = next((line for line in stream if line.strip()), "").lstrip("# ").split()
    for name in ("phot_g_mean_mag", "g_mag", "raw_g_mean_mag", "gmag"):
        if name in header:
            g = np.atleast_1d(np.genfromtxt(path, names=True, usecols=(header.index(name),)))[name]
            if np.isfinite(g).any():
                return float(np.median(g[np.isfinite(g)]))
    return None


def read_transits(path, floor):
    data = np.atleast_1d(np.genfromtxt(path, names=True))
    required = "time value error scan_angle_deg parallax_factor_al transit_index used_by_agis_al".split()
    missing = set(required).difference(data.dtype.names or ())
    if missing:
        raise ValueError("missing columns: " + ", ".join(sorted(missing)))
    mask = (data["used_by_agis_al"] == 1) & (data["error"] > 0)
    for name in required:
        mask &= np.isfinite(data[name])
    if "ccd_index" in data.dtype.names:
        mask &= (data["ccd_index"] >= 1) & (data["ccd_index"] <= 9)
    rows = data[mask]
    if len(rows) == 0:
        raise ValueError("no valid AF CCD measurements")
    visits = []
    for transit in np.unique(rows["transit_index"]):
        group = rows[rows["transit_index"] == transit]
        if np.ptp(group["time"]) > 0.01:
            raise ValueError("transit_index reused at separate epochs")
        if "ccd_index" in group.dtype.names and len(np.unique(group["ccd_index"])) != len(group):
            raise ValueError("duplicate CCD within a transit")
        errors = group["error"]
        w = errors ** -2
        w /= w.sum()
        # Treat calibration noise as shared by all CCD measurements in a transit.
        # If individual IPD errors are unavailable, assume fully correlated CCD errors.
        sigma = w @ errors
        if "ipd_error_al" in group.dtype.names:
            ipd = group["ipd_error_al"]
            if np.all(np.isfinite(ipd) & (ipd > 0) & (ipd <= errors)):
                calibration = np.sqrt(errors**2 - ipd**2)
                sigma = np.hypot(np.linalg.norm(w * ipd), w @ calibration)
        angle = np.deg2rad(group["scan_angle_deg"])
        visits.append((w @ group["time"], w @ group["value"], np.hypot(sigma, floor),
                       w @ np.sin(angle), w @ np.cos(angle), w @ group["parallax_factor_al"],
                       transit, len(group)))
    visits = np.array(sorted(visits)).T
    return visits, len(data), len(rows)


class TransitSensitivity:
    def __init__(self, path):
        # Reuse the CCD selection, weighted transit means and calibration-error model
        # of the companion search to keep the effective sampling identical.
        #from gaia_companions import read_transits
        visits, _, _ = read_transits(path, 0)
        jd, y, error, self.east, self.north, pf, _, _ = visits
        self.t = (jd - np.mean(jd)) / 365.25
        self.span = float(np.ptp(self.t))
        psi = np.arctan2(self.east, self.north)
        self.base = np.column_stack((self.east, self.north, self.t*self.east, self.t*self.north,
                                     pf, np.sin(3*psi), np.cos(3*psi), np.sin(5*psi), np.cos(5*psi)))
        self.y = 1000*y
        self.error = 1000*error
        if len(y) <= self.base.shape[1]+4 or self.span <= 0:
            raise ValueError("insufficient transits for the astrometric baseline and circular orbit")

    def weights(self, dr4_noise):
        sigma = np.maximum(self.error, dr4_noise)
        design = self.base / sigma[:, None]
        if np.linalg.matrix_rank(design) != design.shape[1]:
            raise ValueError("singular astrometric baseline")
        q = np.linalg.qr(design, mode="reduced")[0]
        wy = self.y / sigma
        residual = wy - q @ (q.T @ wy)
        # Standardize for null-fit leverage before estimating a common noise scale.
        residual /= np.sqrt(np.maximum(1 - (q*q).sum(axis=1), 1e-12))
        scale = max(1., 1.4826 * np.median(np.abs(residual - np.median(residual))))
        return sigma*scale, q

    def threshold(self, period, sigma, q, delta_chi2):
        phase = 2*np.pi*self.t / period
        c, s = np.cos(phase), np.sin(phase)
        orbit = np.column_stack((self.east*c, self.east*s, self.north*c, self.north*s))
        orbit /= sigma[:, None]
        orbit -= q @ (q.T @ orbit)
        # Each projected circular-orbit coefficient has mean square 1/3 under
        # isotropic orientations and uniform phase. Trace gives mean signal power.
        information = np.sum(orbit**2) / 3
        return max(np.median(sigma), sqrt(delta_chi2/information)) if information > 0 else np.inf

    def limit(self, mstar, a, distance, sigma, q, delta_chi2):
        # The period changes with companion mass. Scan upwards, then refine the
        # first crossing; the annual parallax degeneracy can make sensitivity uneven.
        angular_separation = 1e6*a/distance
        floor = np.median(sigma)
        if floor > angular_separation/2:
            return None, None, None

        def evaluate(ratio):
            period = sqrt(a**3/(mstar*(1+ratio)))
            required = self.threshold(period, sigma, q, delta_chi2)
            signal = angular_separation*ratio/(1+ratio)
            return signal-required, period, required

        lower = floor/(angular_separation-floor)
        upper = lower
        while evaluate(upper)[0] < 0:
            if upper >= 1:
                return None, None, None
            lower, upper = upper, min(1., upper*1.03)
        for _ in range(32):
            mid = (lower+upper)/2
            if evaluate(mid)[0] >= 0:
                upper = mid
            else:
                lower = mid
        _, period, required = evaluate(upper)
        return upper*mstar*MJUP_PER_MSUN, period, required


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("distance_pc", type=positive_number, help="stellar distance in parsecs")
    parser.add_argument("--series", type=Path, help="Gaia AF epoch table, one star per file")
    parser.add_argument("--gmag", type=float, help="measured apparent Gaia G magnitude")
    parser.add_argument("--delta-chi2", type=positive_number, default=50.,
                        help="required orientation-averaged signal power in series mode (default 50)")
    parser.add_argument("--alpha-uas", type=positive_number, nargs="+", metavar="UAS",
                        help="explicit legacy amplitude override, one or three values (without --series)")
    parser.add_argument("--baseline-years", type=positive_number,
                        help="span for period flags in amplitude-only mode (default 5.5 yr)")
    parser.add_argument("--csv", type=Path, help="write the 45 combinations to this CSV")
    args = parser.parse_args()
    if args.gmag is not None and not isfinite(args.gmag):
        parser.error("--gmag must be finite")
    if args.alpha_uas and (len(args.alpha_uas) not in (1, 3) or args.series or args.gmag is not None):
        parser.error("--alpha-uas takes one or three values and is independent of --series and --gmag")
    if args.series and args.baseline_years:
        parser.error("--series supplies the actual observing span; omit --baseline-years")
    if args.series and args.csv and args.csv.resolve() == args.series.resolve():
        parser.error("output CSV would overwrite the input series")
    survey = None
    g = args.gmag
    origin = "supplied" if g is not None else "dwarf_model"
    if args.series:
        try:
            survey = TransitSensitivity(args.series)
            if g is None:
                g = series_gmag(args.series)
                if g is not None:
                    origin = "series"
        except (ValueError, OSError, ImportError, np.linalg.LinAlgError) as exc:
            parser.error(str(exc))
    explicit = args.alpha_uas
    baseline = survey.span if survey else (args.baseline_years or 5.5)
    mode = "series" if survey else ("manual" if explicit else "dr4_envelope")
    print(f"Mode {mode}, distance {args.distance_pc:g} pc, observing span {baseline:.3f} yr")
    if not explicit:
        print(f"G source: {origin}. " + ("Each row assumes an unreddened main-sequence dwarf."
              if g is None else f"Measured G = {g:.3f} for all trial host masses."))
    if survey:
        print(f"{len(survey.t)} transits; target mean signal delta-chi-square = {args.delta_chi2:g}.")
    print("Mmin in Jupiter masses, P in years; * means P exceeds the observing span.")
    print("A dash indicates an unavailable limit. See the status column.")
    print(f"{'Mstar':>5} {'G':>6}" + "".join(f"{str(a)+' AU Mmin':>13} {'P':>9}" for a in SEPARATIONS_AU) + "  Status")
    dwarf_mass, dwarf_mag = zip(*DWARFS)
    rows = []
    for tenth in range(1, 16):
        mstar = tenth/10
        mag = g
        if g is None and not explicit:
            mag = np.interp(mstar, dwarf_mass, dwarf_mag) + 5*np.log10(args.distance_pc/10)
        dr4 = None
        if mag is not None and G_KNOTS[0] <= mag <= G_KNOTS[-1]:
            dr4 = float(np.exp(np.interp(mag, G_KNOTS, np.log(RSE_UAS))))
        sigma = q = None
        if survey and dr4 is not None:
            try:
                sigma, q = survey.weights(dr4)
            except ValueError as exc:
                parser.error(str(exc))
        cells, statuses = [], []
        for i, a in enumerate(SEPARATIONS_AU):
            mass = period = threshold = None
            status = "ok"
            if explicit or (dr4 is not None and not survey):
                threshold = explicit[i % len(explicit)] if explicit else dr4
                mass, period = mass_limit(mstar, a, args.distance_pc, threshold)
                if mass is None:
                    status = "unreachable_amplitude"
            elif dr4 is None:
                status = "outside_G_range"
            else:
                mass, period, threshold = survey.limit(mstar, a, args.distance_pc, sigma, q, args.delta_chi2)
                if mass is None:
                    status = "no_crossing_q_le_1"
            long_period = None if period is None else period > baseline
            mt = "-" if mass is None else f"{mass:.5g}"
            pt = "-" if period is None else f"{period:.4g}" + ("*" if long_period else "")
            cells.append(f"{mt:>13} {pt:>9}")
            statuses.append(status)
            rows.append(dict(distance_pc=args.distance_pc, stellar_mass_msun=mstar, relative_semimajor_au=a,
                             alpha_threshold_uas=threshold, min_mass_mjup=mass, period_at_min_mass_yr=period,
                             baseline_yr=baseline, period_exceeds_baseline=long_period,
                             threshold_reachable=mass is not None, mode=mode, gmag=mag,
                             g_source=origin if not explicit else "", dr4_rse_uas=dr4,
                             effective_transit_sigma_uas=np.median(sigma) if sigma is not None else None,
                             n_transits=len(survey.t) if survey else None,
                             delta_chi2=args.delta_chi2 if survey else None, status=status))
        gt = "-" if mag is None else f"{mag:.2f}"
        print(f"{mstar:5.1f} {gt:>6}" + "".join(cells) + "  " + "/".join(statuses))
    if args.csv:
        try:
            with args.csv.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            parser.exit(1, f"Could not write CSV: {exc}\n")


if __name__ == "__main__":
    main()
