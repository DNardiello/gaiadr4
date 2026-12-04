# Gaia DR4 epoch astrometry for PyORBIT

These scripts retrieve Gaia epoch astrometry for one source and convert the FITS table into whitespace-separated, CCD-level files for use with PyORBIT.

## Scripts and requirements

- `epoch_astrometry.py` retrieves epoch astrometry from the ESA Gaia Archive and saves it as ECSV, FITS and CSV.
- `epoch_astrometry_aip.py` retrieves the same type of data from Gaia@AIP using its TAP and Data Delivery services.
- `gaia_epoch_astrometry_fits_2_pyorbit.py` expands the FITS table into one row per CCD measurement and creates two filtered ASCII files.

Use **Python 3.12 or later** for the scripts as currently written. The download script imports NumPy, pandas, Astropy, Matplotlib, Astroquery and `gaiasupdate`; the converter requires only NumPy and Astropy. For example:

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

## References

- [Gaia DR4 epoch astrometry metadata](https://gaia.aip.de/metadata/gaiadr4/epoch_astrometry/)
- [ESA gaiasupdate documentation](https://esa.github.io/gaia-supdate/)
- [Gaia DR4 documentation](https://gea.esac.esa.int/archive/documentation/GDR4/)
