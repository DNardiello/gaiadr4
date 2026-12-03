import os
import utils
import logging
import numpy as np
import pandas as pd
from astropy.time import Time
import matplotlib.pyplot as plt
from astroquery.gaia import Gaia
from gaiasupdate.epoch_astrometry import GaiaEpochAstrometryArchive



def save_table(table, filename, file_format="fits", overwrite=True):
    """Save a table, encoding complex columns as JSON for FITS and CSV."""
    import json
    import numpy as np
    from astropy.table import Column

    def to_python(value):
        """Convert NumPy values and masked arrays to Python objects."""
        if value is np.ma.masked:
            return None
        if isinstance(value, (np.ndarray, np.ma.MaskedArray)):
            return to_python(value.tolist())
        if isinstance(value, (list, tuple)):
            return [to_python(item) for item in value]
        if isinstance(value, np.generic):
            return to_python(value.item())
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value

    file_format = file_format.strip().lower()

    if file_format in {"ascii", "ecsv"}:
        table.write(
            filename,
            format="ascii.ecsv",
            overwrite=overwrite,
        )

    elif file_format in {"fits", "csv"}:
        output = table.copy(copy_data=True)

        for column in table.itercols():
            if column.dtype.kind == "O" or column.ndim > 1:
                values = [
                    json.dumps(to_python(value), ensure_ascii=True)
                    for value in column
                ]

                output.replace_column(
                    column.name,
                    Column(values, name=column.name),
                )

        if file_format == "fits":
            output.write(
                filename,
                format="fits",
                serialize_method="data_mask",
                overwrite=overwrite,
            )
        else:
            output.write(
                filename,
                format="ascii.csv",
                fast_writer=False,
                overwrite=overwrite,
            )

    else:
        raise ValueError("Supported formats: ascii, ecsv, fits, csv.")

    print(f"Table saved to: {filename}")





logger = logging.getLogger()
logger.setLevel(logging.INFO)

#Gaia.login()
# Gaia.login_gui()                                          # Login via graphic interface (pop-up window)
Gaia.login(user='username')     #   Here your ESA username
# Gaia.logout()

schema       = 'gaiadr4'
data_release = 'Gaia DR4'
rtype          = 'EPOCH_ASTROMETRY'
data_structure = 'DATAMODEL_GAIA'


inp_id         = np.int64(5137855525488932864)
dl             = Gaia.load_data(ids = [inp_id], data_release=data_release, retrieval_type=rtype, data_structure=data_structure)

# The code below extracts the data and export it to a pandas DataFrame =======
tb = dl[f'{rtype}_{data_release.replace(' ','_')}_{inp_id}_{data_structure}.xml'][0].to_table()
df = tb.to_pandas()

print(f"* DataLink output contains {len(df)} transits for {len(df['source_id'].unique())} source(s) - displaying first two entries:")
print(df[0:])

save_table(tb, "epoch_astrometry.txt", file_format="ascii")
save_table(tb, "epoch_astrometry.fits", file_format="fits")
save_table(tb, "epoch_astrometry.csv", file_format="csv")

