# Gaia DR4 companion mass limits

`gaia_mass_limits.py` estimates the minimum mass of a dark companion for a grid of 15 trial primary masses (0.1–1.5 solar masses) and relative semimajor axes of 1, 5 and 10 AU. Distances are in parsecs, output masses in Jupiter masses and periods in Julian years. Each row represents a different trial primary mass. A luminous secondary requires a model for the light ratio in the Gaia band.

## Running the program

Use Python 3.8+ and NumPy. Series mode also imports `read_transits` from the neighbouring `gaia_companions.py`. The curve is embedded and the program runs offline.

```bash
# Distance only: a different main-sequence G magnitude for each primary mass
python3 gaia_mass_limits.py 50

# One measured apparent G for all trial masses
python3 gaia_mass_limits.py 50 --gmag 12

# Use actual scan geometry, transit errors and measured AL positions
python3 gaia_mass_limits.py 50 --series astro.dat --gmag 12 --csv limits.csv

# Explicit legacy amplitude thresholds (microarcseconds at 1, 5 and 10 AU)
python3 gaia_mass_limits.py 50 --alpha-uas 60 100 180
```

`astro.dat` must be in pyORBIT format.
The example values 50 pc and G = 12 illustrate the interface. Supply your target's distance and apparent G. For the input format shown by `astro.dat`, the magnitude must come from another measurement or the dwarf approximation. The code uses, in order, `--gmag`, the median finite value from a supported magnitude column (`phot_g_mean_mag`, `g_mag`, `raw_g_mean_mag`, `gmag`), or an unreddened dwarf sequence. For the latter, it interpolates absolute G versus mass, then adds the distance modulus. This assumption can be inaccurate for giants, pre-main-sequence stars, extinguished or blended sources. [Pecaut & Mamajek dwarf sequence, machine-readable table](https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt)

## Magnitude-dependent DR4 reference

The reference is the **per-transit dispersion of along-scan residuals**. The code interpolates rounded, visually sampled points from the dashed blue curve in figures 5 and 6 of the DR4 exoplanet processing paper, linearly in log scatter versus G. At G = 6, 9.5, 12.3, 15 and 19 the adopted values are approximately 40, 35, 28, 82 and 720 microarcseconds. The rise at very bright magnitudes incorporates the increase in measured residuals. The supported range is 2.5 ≤ G ≤ 20. The published trend describes an ensemble of sources. The tabulated knots in this program are an approximation to that curve. [Sahlmann et al., sections 5.2–5.3, figures 5–7](https://arxiv.org/pdf/2612.02820#page=10) · [Gaia DR4 epoch astrometry documentation](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)

**Without a series**, the amplitude threshold is one reference transit dispersion. This uses the approximate empirical lower envelope of published orbital amplitudes for a quick, optimistic estimate. The observing span defaults to 5.5 years and affects the coverage flag only. Use `--baseline-years` to change it. `--alpha-uas` explicitly selects the older manual mode and accepts one or three positive amplitudes.

**With a series**, the detection estimate is conditional on the actual observations and a circular orbit at the trial period.

1. The input is a whitespace-delimited CCD table with header names `time` (days), `value` and `error` (mas), `scan_angle_deg`, `parallax_factor_al`, `transit_index` and `used_by_agis_al`. Valid AF measurements used by AGIS are combined into one weighted observation per transit. The shared reader uses `ccd_index` and `ipd_error_al` when supplied.
2. Each transit uncertainty is the larger of its propagated error and the DR4 magnitude reference. A weighted single-star fit removes position, proper motion, parallax and the third and fifth scan-angle harmonics. A robust scale from the standardized, leverage-adjusted residuals inflates the errors if needed. A real, unmodelled orbit can inflate this scale, particularly in a source already showing orbital motion. The covariance model treats different transits as independent.
3. At each trial mass the program computes the reflex semimajor axis and period together. For mass ratio q = companion mass / primary mass, the amplitude in microarcseconds is `1e6 * a_AU / d_pc * q / (1 + q)`. The period in years is `sqrt(a_AU**3 / (Mstar_Msun * (1 + q)))`.
4. The four projected circular-orbit columns are evaluated at the observed times and scan angles, weighted, and projected off the fitted baseline. For unit angular semimajor axis, the orientation- and phase-averaged signal power is the sum of squares of those residualized columns divided by three. This follows from isotropic orientation and uniform orbital phase.
5. The reported limit is the first estimated mass reaching **both** one median effective transit uncertainty in angular amplitude and an orientation-averaged signal contribution to Δχ² of 50. Use `--delta-chi2` to change the latter (for example 30 or 100). These are explicit screening choices informed by the DR4 comparison in section 5.3. The mass scan begins at the amplitude bound, advances by 3% in mass ratio up to q = 1, and refines the first bracket by bisection. The result is a sensitivity estimate for a specified period. A requested probability of blind period recovery would require injection and recovery through the period-search pipeline. [Sahlmann et al., sections 5.3 and 6.1](https://arxiv.org/html/2612.02820v1)

At periods near one year, parallactic motion can absorb orbital signal. At long periods, proper motion can absorb much of the observed arc. Series mode includes both effects in the projection. A measurable departure from a single-star trajectory can occur even when the period is poorly constrained.

## Output

The terminal shows one row per primary mass, followed by the status for 1, 5 and 10 AU in that order. An asterisk marks a period longer than the observing span. `--csv PATH` writes 45 rows and replaces an existing output at the same path.

| CSV column | Meaning |
| --- | --- |
| `distance_pc` | Input distance in parsecs. |
| `stellar_mass_msun` | Trial primary mass in solar masses. |
| `relative_semimajor_au` | Relative orbital semimajor axis in AU. |
| `alpha_threshold_uas` | Required photocentre semimajor axis in microarcseconds. In series mode this is evaluated at the crossing period. |
| `min_mass_mjup` | Minimum dark-companion mass estimated under the selected criterion, in Jupiter masses. |
| `period_at_min_mass_yr` | Keplerian period at that mass, in years. |
| `baseline_yr` | Actual transit time span in series mode, otherwise the assumed span. |
| `period_exceeds_baseline` | True when the period exceeds that span. Blank if the period is unavailable. |
| `threshold_reachable` | True if the selected mode returned a mass. Inspect the status for unavailable limits. |
| `mode` | `series` for the data-based estimate, `dr4_envelope` for the magnitude-only estimate, or `manual` for an explicit amplitude. |
| `gmag` | Apparent Gaia G used for this row. Blank in manual mode. |
| `g_source` | `supplied`, `series` or `dwarf_model` identifies where G came from. |
| `dr4_rse_uas` | Magnitude-based reference transit scatter in microarcseconds. |
| `effective_transit_sigma_uas` | Median final per-transit uncertainty in microarcseconds, including the empirical scale adjustment. |
| `n_transits` | Number of retained transits in series mode. |
| `delta_chi2` | Required orientation-averaged signal power in series mode. |
| `status` | `ok`, `outside_G_range`, `no_crossing_q_le_1` for no crossing within the series mass search, or `unreachable_amplitude` when the required angular amplitude equals or exceeds the limiting reflex orbit. |

Blank numeric fields indicate an unavailable result or a quantity outside the selected mode.
