#!/usr/bin/env python3
"""Download Gaia DR4 epoch astrometry for one source from Gaia@AIP.

Requires an AIP API token (not the ESA Gaia Archive credentials), PyVO >= 1.7,
requests, numpy and astropy. See --help for configuration and usage.
"""

import argparse
import getpass
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pyvo
import requests
from astropy.table import Column, Table

TAP_URL = "https://gaia.aip.de/tap"
DELIVERY_URL = "https://gaia.aip.de/uws/data-delivery"
REQUIRED_COLUMNS = {
    "source_id", "obs_time_tcb", "obs_time_bary_corr", "centroid_pos_al",
    "centroid_pos_error_al", "scan_pos_angle", "parallax_factor_al",
    "used_by_agis_al", "ccd_proc_flags", "ipd_error_al", "calculated_pos_ac",
}


def json_value(value):
    """Convert array entries and masked values to JSON-compatible values."""
    if value is np.ma.masked or value is None:
        return None
    if isinstance(value, np.ma.MaskedArray):
        return json_value(value.tolist(fill_value=None))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def save_table(table, path, output_format):
    """Save arrays as JSON strings in FITS/CSV, preserving CCD indices."""
    if output_format == "ecsv":
        table.write(path, format="ascii.ecsv", overwrite=False)
        return
    output = table.copy(copy_data=True)
    for col in table.itercols():
        if col.dtype.kind == "O" or col.ndim > 1:
            values = [json.dumps(json_value(value), allow_nan=False) for value in col]
            output.replace_column(col.name, Column(values, name=col.name))
    if output_format == "fits":
        output.write(path, format="fits", serialize_method="data_mask", overwrite=False)
    else:
        output.write(path, format="ascii.csv", fast_writer=False, overwrite=False)


def source_id_argument(value):
    try:
        source_id = int(value)
        if not 0 < source_id < 2**63:
            raise ValueError
        return source_id
    except ValueError:
        raise argparse.ArgumentTypeError("source_id must be a positive signed 64-bit integer")


def download(source_id, token):
    """Run the documented AIP TAP + Data Delivery UWS workflow."""
    session = requests.Session()
    session.headers["Authorization"] = f"Token {token}"
    service = pyvo.dal.TAPService(TAP_URL, session=session)
    query = f"SELECT source_id FROM gaiadr4.gaia_source WHERE source_id = {source_id}"

    print(f"Submitting source selection for {source_id}...")
    tap_job = service.submit_job(query)
    print(f"TAP job: {tap_job.url}")
    tap_job.run()
    tap_job.wait()
    tap_job.raise_if_error()
    sources = tap_job.fetch_result().to_table()
    if len(sources) == 0:
        raise RuntimeError(f"Source {source_id} was not found in gaiadr4.gaia_source.")
    if len(sources) != 1:
        raise RuntimeError(f"Expected one source, received {len(sources)} rows.")

    print("Requesting epoch_astrometry through Data Delivery...")
    response = session.post(
        DELIVERY_URL,
        data={"job_id": str(tap_job.job_id), "table_name": "epoch_astrometry"},
        timeout=120,
    )
    response.raise_for_status()
    parsed = urlparse(response.url)
    if parsed.scheme != "https" or parsed.hostname != "gaia.aip.de":
        raise RuntimeError("Unexpected Data Delivery job URL; refusing to send the API token.")
    delivery_job = pyvo.dal.AsyncTAPJob(response.url, session=session)
    print(f"Data Delivery job: {delivery_job.url}")
    delivery_job.run()
    delivery_job.wait()
    delivery_job.raise_if_error()
    table = delivery_job.fetch_result().to_table()
    if not len(table):
        raise RuntimeError(f"No epoch astrometry was returned for source {source_id}.")
    missing = REQUIRED_COLUMNS - set(table.colnames)
    if missing:
        raise RuntimeError("AIP result is missing required columns: " + ", ".join(sorted(missing)))
    if any(np.ma.is_masked(v) or int(v) != source_id for v in table["source_id"]):
        raise RuntimeError("AIP returned a missing or unexpected source_id.")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_id", type=source_id_argument, help="Gaia DR4 source_id")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="output directory (default: current directory)")
    parser.add_argument("--token-file", type=Path, help="local file containing an AIP API token")
    args = parser.parse_args()
    if args.token_file:
        token = args.token_file.expanduser().read_text(encoding="utf-8").strip()
    else:
        token = os.environ.get("GAIA_AIP_TOKEN", "").strip()
        if not token:
            token = getpass.getpass("Gaia@AIP API token: ").strip()
    if token.lower().startswith("token "):
        token = token[6:].strip()
    if not token:
        parser.error("an AIP API token is required")
    if not args.output_dir.is_dir():
        parser.error(f"output directory does not exist: {args.output_dir}")
    prefix = args.output_dir / f"epoch_astrometry_aip_{args.source_id}"
    outputs = [(prefix.with_suffix(".fits"), "fits"),
               (prefix.with_suffix(".csv"), "csv"),
               (prefix.with_suffix(".ecsv"), "ecsv")]
    existing = [str(path) for path, _ in outputs if path.exists()]
    if existing:
        parser.error("output already exists: " + ", ".join(existing))
    table = download(args.source_id, token)
    print(f"Received {len(table)} transit rows.")
    for path, output_format in outputs:
        save_table(table, path, output_format)
        print(f"Saved: {path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted by user.")
