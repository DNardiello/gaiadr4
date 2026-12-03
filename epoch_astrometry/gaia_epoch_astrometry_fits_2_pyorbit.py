#!/usr/bin/env python3
"""Espande l'astrometria Gaia DR4 da FITS a una riga per CCD.

Uso: python gaia_fits_to_pyorbit.py [input.fits] [output_af.dat] [output_agis.dat]
Richiede astropy e numpy. Gli indici di transito e CCD sono zero-based:
CCD 0 = SkyMapper, CCD 1 = AF1, ecc.; gli indici originali sono conservati.
"""

# Parametri PyORBIT: modificarli qui secondo la propria configurazione.
JIT = 0
OFF = -1
SUB = -1

import argparse
import json
from pathlib import Path

import numpy as np
from astropy.table import Table

JD_TCB_2010 = 2455197.5
NS_PER_DAY = 86400 * 10**9
CCD_COLUMNS = (
    'obs_time_tcb', 'centroid_pos_al', 'centroid_pos_error_al',
    'scan_pos_angle', 'used_by_agis_al', 'ccd_proc_flags',
    'ipd_error_al', 'calculated_pos_ac',
)
HEADER = ('time value error jit off sub scan_angle_deg parallax_factor_al '
          'transit_index ccd_index used_by_agis_al ccd_proc_flags '
          'ipd_error_al calculated_pos_ac')


def missing(value):
    if value is None or np.ma.is_masked(value):
        return True
    if isinstance(value, (float, np.floating)):
        return not np.isfinite(value)
    return False


def as_array(value, name, transit):
    if missing(value):
        return []
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Transito {transit}: JSON non valido in {name}') from exc
    if value is None:
        return []
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f'Transito {transit}: {name} non è una serie CCD')
    return value


def convert(input_path, output_path, agis_path):
    table = Table.read(input_path, format='fits')
    required = set(CCD_COLUMNS) | {'obs_time_bary_corr', 'parallax_factor_al'}
    absent = required - set(table.colnames)
    if absent:
        raise ValueError('Colonne mancanti: ' + ', '.join(sorted(absent)))
    if 'source_id' in table.colnames and len(set(table['source_id'])) > 1:
        raise ValueError('Il FITS contiene più sorgenti: selezionarne una prima della conversione.')
    result = []
    skipped = 0
    skymapper = 0
    for transit_index, row in enumerate(table):
        arrays = {name: as_array(row[name], name, transit_index) for name in CCD_COLUMNS}
        n_ccd = len(arrays['obs_time_tcb'])
        # Una serie vuota rappresenta dati mancanti; lunghezze diverse ma non
        # vuote sono un errore, per non associare misure a CCD sbagliati.
        for name, arr in arrays.items():
            if len(arr) not in (0, n_ccd):
                raise ValueError(f'Transito {transit_index}: {name} ha {len(arr)} elementi, attesi {n_ccd}')
        for ccd_index in range(n_ccd):
            if ccd_index == 0:
                skymapper += 1
                continue
            values = {name: arr[ccd_index] if len(arr) else None for name, arr in arrays.items()}
            corr, parallax = row['obs_time_bary_corr'], row['parallax_factor_al']
            if missing(corr) or missing(parallax) or any(missing(v) for v in values.values()):
                skipped += 1
                continue
            # TCB baricentrico: tempo di osservazione + correzione, in ns
            # dal 2010-01-01T00:00:00 TCB, convertito in JD.
            time = JD_TCB_2010 + (int(values['obs_time_tcb']) + float(corr)) / NS_PER_DAY
            result.append((time, float(values['centroid_pos_al']),
                           float(values['centroid_pos_error_al']), JIT, OFF, SUB,
                           float(values['scan_pos_angle']), float(parallax),
                           transit_index, ccd_index, int(values['used_by_agis_al']),
                           int(values['ccd_proc_flags']), float(values['ipd_error_al']),
                           float(values['calculated_pos_ac'])))
    if not result:
        raise ValueError('Nessuna osservazione completa trovata; file di output non creato.')
    result.sort(key=lambda r: r[0])
    fmt = ('{:.12f} {:.12f} {:.12f} {} {} {} {:.12f} {:.12f} '
           '{} {} {} {} {:.12f} {:.12f}\n')
    agis = [item for item in result if item[10] == 1]
    for path, rows in ((output_path, result), (agis_path, agis)):
        with open(path, 'w', encoding='ascii') as out:
            out.write('# ' + HEADER + '\n')
            for item in rows:
                out.write(fmt.format(*item))
        print(f'{path}: {len(rows)} righe CCD, {len({item[8] for item in rows})} transiti')
    print(f'Transiti nel FITS: {len(table)}; CCD SkyMapper esclusi: {skymapper}; '
          f'CCD AF incompleti esclusi: {skipped}')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', nargs='?', default='epoch_astrometry.fits')
    parser.add_argument('output', nargs='?', default='epoch_astrometry_pyorbit_af.dat')
    parser.add_argument('output_agis', nargs='?', default='epoch_astrometry_pyorbit_agis.dat')
    args = parser.parse_args()
    paths = [Path(p).resolve() for p in (args.input, args.output, args.output_agis)]
    if len(set(paths)) != 3:
        parser.error('Input e i due output devono essere file diversi.')
    convert(args.input, args.output, args.output_agis)


if __name__ == '__main__':
    main()
