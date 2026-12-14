# Gaia DR4 epoch astrometry for PyORBIT

These scripts retrieve Gaia epoch astrometry for one source and convert the FITS table into whitespace-separated, CCD-level files for use with PyORBIT.

## Scripts and requirements

- `epoch_astrometry.py` retrieves epoch astrometry from the ESA Gaia Archive and saves it as ECSV, FITS and CSV.
- `epoch_astrometry_aip.py` retrieves the same type of data from Gaia@AIP using its TAP and Data Delivery services.
- `gaia_epoch_astrometry_fits_2_pyorbit.py` expands the FITS table into one row per CCD measurement and creates two filtered ASCII files.
- `plot_gaia_astrometric_orbit.py` plots the stellar reflex motion and the planet orbit relative to its host star from PyORBIT results.

Use **Python 3.12 or later** for the scripts as currently written. The download script imports NumPy, pandas, Astropy, Matplotlib, Astroquery and `gaiasupdate`; the converter requires only NumPy and Astropy; the plotting script requires NumPy and Matplotlib. For example:

```bash
python -m pip install numpy pandas astropy matplotlib astroquery gaiasupdate "pyvo>=1.7" requests
```

The download script also imports `utils`, which is not included here and is not used by the script. Supply the intended module or remove that unused import before running it. Retrieving the data requires network access and a Gaia Archive account.

## 1. Download epoch astrometry from ESA

Edit `epoch_astrometry.py` before running it:

1. Replace the username in `Gaia.login(user='username')` with your own Gaia Archive username. Authentication is handled by Astroquery; do not put passwords in the script or commit credentials to GitHub.
2. Replace `inp_id` with the Gaia source ID of interest.
3. Check `data_release`, `rtype` and `data_structure` against the data product available in your Gaia Archive environment. The script currently uses `Gaia DR4`, `EPOCH_ASTROMETRY` and `DATAMODEL_GAIA` and expects a particular DataLink response key. If the archive changes the response naming, adjust the key used to retrieve the table.

Run from the directory in which you want to save the data:

```bash
python epoch_astrometry.py
```

The script writes the following files in the current working directory, overwriting existing files with the same names:

| File | Contents |
| --- | --- |
| `epoch_astrometry.txt` | Astropy ECSV table, despite the `.txt` extension. |
| `epoch_astrometry.fits` | FITS table, used as input by the converter. |
| `epoch_astrometry.csv` | CSV representation of the table. |

For FITS and CSV output, the script serializes array-valued and object-valued columns as JSON strings. Each input table row represents a field-of-view transit, with CCD-level quantities stored in arrays.

## Alternative: download epoch astrometry from Gaia@AIP

`epoch_astrometry_aip.py` retrieves one Gaia DR4 source through the [Gaia@AIP Data Delivery Service](https://gaia.aip.de/cms/services/data-delivery-service). The script first submits a TAP query selecting the `source_id` from `gaiadr4.gaia_source`, then requests the `epoch_astrometry` product for that query job. AIP distributes this product through Data Delivery rather than a direct query of the epoch-astrometry table.

This script requires NumPy, Astropy, requests and PyVO 1.7 or later. A Gaia@AIP account and API token are required; these are separate from ESA Gaia Archive credentials. After signing in to Gaia@AIP, open the user menu and select **API Token**. See the [AIP scripted-access guide](https://gaia.aip.de/cms/services/scripted-access/) for details.

Run the script with the desired Gaia DR4 source ID:

```bash
python epoch_astrometry_aip.py 600698184764497664
```

If no token is provided by another method, the script prompts for it without displaying the entered characters. Alternatively, place the token in a local file outside the repository and pass its path:

```bash
python epoch_astrometry_aip.py 600698184764497664 --token-file ~/.config/gaia/aip_token
```

Restrict access to a token file, for example with `chmod 600 ~/.config/gaia/aip_token`. The token is stored as plain text in that file. Keep it out of the repository, scripts and shared logs. As another option, the script reads `GAIA_AIP_TOKEN` from the environment if `--token-file` is not supplied. The file or environment variable can contain the token with or without the `Token ` prefix.

The script prints the server-side TAP and Data Delivery job URLs. It writes the following files in the current directory; use `--output-dir /path/to/existing/directory` to select another directory. It stops without overwriting existing output files.

| File | Contents |
| --- | --- |
| `epoch_astrometry_aip_<source_id>.fits` | FITS table with CCD arrays encoded as JSON strings. |
| `epoch_astrometry_aip_<source_id>.csv` | CSV table with CCD arrays encoded as JSON strings. |
| `epoch_astrometry_aip_<source_id>.ecsv` | Astropy ECSV table. |

To convert the downloaded FITS into the two PyORBIT files, pass it explicitly to the converter:

```bash
python gaia_epoch_astrometry_fits_2_pyorbit.py \
    epoch_astrometry_aip_600698184764497664.fits \
    epoch_astrometry_pyorbit_af.dat epoch_astrometry_pyorbit_agis.dat
```

The AIP download has not yet been tested end to end with a live account. Local tests verified the serialization and conversion of representative CCD arrays; actual responses depend on the service.

## 2. Convert to CCD-level ASCII

Run the converter in the directory containing the FITS file:

```bash
python gaia_epoch_astrometry_fits_2_pyorbit.py
```

Or provide an input file and two output paths, in that order:

```bash
python gaia_epoch_astrometry_fits_2_pyorbit.py input.fits output_af.dat output_agis.dat
```

The defaults are:

| File | Selection |
| --- | --- |
| `epoch_astrometry_pyorbit_af.dat` | Complete CCD measurements with `ccd_index > 0`, excluding SkyMapper. |
| `epoch_astrometry_pyorbit_agis.dat` | The same selection, further restricted to `used_by_agis_al == 1`. |

The outputs are overwritten if they already exist. Input and output paths must be different. The AGIS file can contain only the header when no complete AF measurement was used by AGIS.

Set the PyORBIT bookkeeping values near the top of the converter before running it:

```python
JIT = 0
OFF = -1
SUB = -1
```

The converter handles both CCD arrays and the JSON-encoded arrays produced by the download scripts. It skips a CCD row if any field needed for the output is missing, masked, null, NaN or infinite. It checks CCD-array lengths and stops on incompatible nonempty arrays, rather than silently associating values with the wrong CCD. It expects a single source per file and rejects multiple sources when a `source_id` column is present. Rows are sorted by time.

`transit_index` is the original zero-based row index in the FITS table, not Gaia's `transit_id`; it can have gaps after filtering. `ccd_index` is the original zero-based array index: 0 is SkyMapper, 1 is AF1, and so on. The source `transit_id` is not included in the exported files; use `transit_index` to locate the corresponding row in the original FITS table.

## Output columns

Each file starts with a commented header and contains the following columns in order:

| # | Column | Meaning |
| ---: | --- | --- |
| 1 | `time` | Barycentric Julian date in the TDB scale (BJD_TDB), in days. |
| 2 | `value` | `centroid_pos_al`: along-scan centroid position, in mas. |
| 3 | `error` | `centroid_pos_error_al`: formal along-scan centroid uncertainty, in mas. |
| 4 | `jit` | User-defined PyORBIT jitter index. |
| 5 | `off` | User-defined PyORBIT offset index. |
| 6 | `sub` | User-defined PyORBIT subset index. |
| 7 | `scan_angle_deg` | `scan_pos_angle`, in degrees. |
| 8 | `parallax_factor_al` | Along-scan parallax factor, repeated for each CCD in the transit. |
| 9 | `transit_index` | Zero-based row index in the original FITS table. |
| 10 | `ccd_index` | Zero-based CCD array index. |
| 11 | `used_by_agis_al` | `1` if Gaia used the CCD observation in its AL astrometric solution, otherwise `0`. |
| 12 | `ccd_proc_flags` | Gaia CCD processing flags. |
| 13 | `ipd_error_al` | Along-scan image-parameter-determination uncertainty, in mas. |
| 14 | `calculated_pos_ac` | Calculated across-scan local-plane coordinate, in mas. |

The converter first computes the barycentric time in TCB as

```text
JD_TCB = 2455197.5 + (obs_time_tcb + obs_time_bary_corr) / 86400e9
```

Both input quantities are in nanoseconds; the reference epoch is 2010-01-01 00:00:00 TCB. This follows the time convention and barycentric correction used by [ESA's gaiasupdate](https://esa.github.io/gaia-supdate/_modules/gaiasupdate/epoch_astrometry.html). The converter then uses `astropy.time.Time` to convert this barycentric TCB time to TDB; the output `time` column is BJD_TDB. The barycentric correction is applied only once, before the time-scale conversion. The output filenames are unchanged, so rerunning the converter overwrites any previous TCB outputs.

## Choosing a sample

The AF file retains complete observations regardless of whether AGIS used them or whether their processing flags are nonzero. The AGIS file makes it possible to compare against the subset used in the Gaia solution. Neither file applies an error threshold or a `ccd_proc_flags == 0` cut. A nonzero flag does not always mean the observation failed: see the [gaiasupdate flag definitions](https://esa.github.io/gaia-supdate/_modules/gaiasupdate/utils.html) before choosing a stricter selection. Inspect uncertainties and fit residuals for the scientific application.

For the example FITS used to develop the converter, the AF file contains 546 CCD measurements from 62 transits and the AGIS subset contains 469 measurements from 53 transits. Counts depend on the input source and file.

## 3. Plot the stellar reflex motion and planet orbit

`plot_gaia_astrometric_orbit.py` reads PyORBIT 12 results and produces a four-panel PNG or PDF:

- **Stellar reflex motion:** the sky-projected motion of the star relative to the system barycentre, in mas. This approximates the photocentre motion when the companion contributes negligible light.
- **Planet orbit:** the sky-projected planet position relative to the star, in AU. The star is fixed at `(0, 0)`. The plot lists the central sample's relative semimajor axis `a`, eccentricity `e`, inclination `i`, planet argument of periastron `omega_p` and ascending-node longitude `Omega`.
- **Two time-series panels:** east and north components of the stellar reflex motion.

The black points and error segments on the stellar panels are **model-conditioned along-scan constraints**: Gaia measures the along-scan coordinate, while the across-scan coordinate comes from the chosen central model. They are not independent two-dimensional Gaia positions. The planet panel is derived from the same model; it does not show directly imaged planet measurements. Astrometry alone has a 180-degree ascending-node ambiguity.

### Required PyORBIT outputs

Run `pyorbit_results` for the fit with the options that write posterior samples and model files, for example:

```bash
pyorbit_results emcee config.yaml -wp True -ws True -w True
```

The plot directory must contain aligned physical planet samples in `planet_samples/`, sampler values and scores in `all_samples/`, and the corresponding model file in `MAP_model_files/`, `sampleMED_model_files/` or `model_files/`. The `pyorbit_results` log is also needed to identify the stellar sampler transformations and, by default, the global reference time. The script reads planet parameters in physical units; it does not treat sampled `cos(i)` or logarithmic masses as degrees or physical masses.

For example, with the input data and results in the current directory:

```bash
python plot_gaia_astrometric_orbit.py \
    --plot-dir gaia5b/emcee_plot \
    --data gaia5b.txt \
    --results-log gaia5b_results.log \
    --dataset gaia4_epoch_astrometry \
    --orbit-model gaia_astrometric_companion_b \
    --planet b \
    --central map \
    --output gaia5b_orbit.png
```

Adjust `--dataset` and `--orbit-model` to match the expanded names used in your fit and model filenames. To specify a model file directly, use `--model-file /path/to/file.dat`. `--central map` selects the maximum-posterior sample; `samplemed` selects PyORBIT's sample closest to the median. With `median`, the script uses an approximate physical sample and warns that it may not coincide with PyORBIT's coordinate-wise median model.

The script compares the central orbit projected along each scan with the selected PyORBIT model file and reports the maximum difference in mas. A warning means the chosen samples, model file, reference epoch or scan-angle conventions should be checked. `--tref` can override the global orbital reference epoch in BJD, but the results log is still needed for the stellar sampling spaces. This global epoch is distinct from Gaia's catalogue reference epoch.

### Axis limits and star symbol

The four limits options accept `MIN MAX` in increasing numerical order:

| Option | Panel and units |
| --- | --- |
| `--xlim MIN MAX` | Stellar reflex Δα*, in mas. |
| `--ylim MIN MAX` | Stellar reflex Δδ, in mas. |
| `--planet-xlim MIN MAX` | Planet-relative Δα*, in AU. |
| `--planet-ylim MIN MAX` | Planet-relative Δδ, in AU. |

By default, the horizontal sky-coordinate axis is reversed, with east to the left. Supply limits as `MIN MAX` regardless; use `--keep-ra-direction` to display increasing Δα* from left to right.

Customize the star symbol with `--star-marker` (a Matplotlib marker such as `'*'`, `'o'` or `'D'`), `--star-color` (a color name or hex code) and `--star-size` (marker area in points squared). In the stellar panel, the symbol marks the central-model star position at `--star-epoch` in BJD; by default it uses the fit's global reference time. In the planet-relative panel, the star remains at the origin and the planet dot marks the position at the same epoch.

For example, append these options to the plotting command above:

```bash
    --xlim -1.5 1.5 --ylim -1.5 1.5 \
    --planet-xlim -1 1 --planet-ylim -1 1 \
    --star-marker '*' --star-color gold --star-size 120 \
    --star-epoch 2460000
```

Place the options before `--output` or otherwise within the same command; do not run the fragment by itself. Use `--n-draws 100` to plot 100 posterior orbit realizations, or `--n-draws 0` to omit them. See all options with:

```bash
python plot_gaia_astrometric_orbit.py --help
```

## References

- [Gaia DR4 epoch astrometry metadata](https://gaia.aip.de/metadata/gaiadr4/epoch_astrometry/)
- [ESA gaiasupdate documentation](https://esa.github.io/gaia-supdate/)
- [Gaia DR4 documentation](https://gea.esac.esa.int/archive/documentation/GDR4/)
