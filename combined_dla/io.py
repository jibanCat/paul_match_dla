"""Catalog loading + per-finder column preparation.

``prepare_catalog`` is the rename/id step from the original prep loop
(``match_dla_cats.py:163``), factored out and applied to one catalog. It mutates
the table in place (adding ``dla_id_<suf>`` and suffixing the science/diagnostic
columns) and returns it.
"""
import numpy as np
from astropy.io import fits
from astropy.table import Table


def load_catalog(filepath, hdu_index=1):
    """Load a FITS table HDU into an :class:`~astropy.table.Table`.

    Parameters
    ----------
    filepath : str
        Path to a finder catalog FITS file.
    hdu_index : int, optional
        Index of the binary-table HDU holding the catalog. Defaults to ``1``
        because the DESI DLA finder catalogs store their table in the first
        extension; HDU 0 is the (empty) PrimaryHDU and carries no rows.

    Returns
    -------
    astropy.table.Table
        The HDU's binary table. A missing file raises astropy's usual
        ``FileNotFoundError``/``OSError`` (no silent ``None`` return).
    """
    with fits.open(filepath) as hdul:
        return Table(hdul[hdu_index].data)


def prepare_catalog(cat, suffix):
    """Add ``dla_id_<suf>`` and rename science/diagnostic columns to the
    ``*_<SUF>`` convention.

    **Mutates the input table in place** (adds ``dla_id_<suf>`` and renames
    columns) and returns it. The required ``TARGETID``/``Z_DLA``/``NHI`` columns
    must be present — their absence raises :class:`ValueError` here (a clear,
    early error naming the finder and the missing column) instead of surfacing
    as a cryptic ``KeyError`` deep inside matching. Optional per-finder
    diagnostic columns that are absent are silently skipped.

    Raises
    ------
    ValueError
        If ``cat`` lacks any of ``TARGETID``, ``Z_DLA`` or ``NHI``.
    """
    required = {"TARGETID", "Z_DLA", "NHI"}
    missing = required - set(cat.colnames)
    if missing:
        raise ValueError(
            f"{suffix} catalog is missing required column(s) {sorted(missing)}; "
            f"present columns: {sorted(cat.colnames)}")

    suf = suffix
    cat[f"dla_id_{suf.lower()}"] = np.arange(len(cat))

    for old, new in [("Z_DLA", f"Z_DLA_{suf}"),
                     ("Z_DLA_ERR", f"Z_DLA_ERR_{suf}"),
                     ("NHI", f"NHI_{suf}")]:
        try:
            cat.rename_column(old, new)
        except KeyError:
            pass

    # NHI error column has finder-specific names: CNN uses NHI_STD, others NHI_ERR
    try:
        if "NHI_STD" in cat.colnames and suf == "CNN":
            cat.rename_column("NHI_STD", f"NHI_STD_{suf}")
        elif "NHI_ERR" in cat.colnames:
            cat.rename_column("NHI_ERR", f"NHI_ERR_{suf}")
    except KeyError:
        pass

    # per-finder diagnostics (CNN:DLA_CONFIDENCE, GP:P_DLA+DLAFLAG, TMP:DELTACHI2)
    for extra in ["P_DLA", "DELTACHI2", "DLA_CONFIDENCE", "DLAFLAG"]:
        try:
            cat.rename_column(extra, f"{extra}_{suf}")
        except KeyError:
            pass

    return cat
