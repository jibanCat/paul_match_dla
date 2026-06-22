"""End-to-end orchestration: paths in -> combined Table -> FITS out."""
import getpass
import os
from datetime import datetime, timezone

from astropy.io import fits

from .config import CombineConfig
from .io import load_catalog, prepare_catalog
from .merge import finalize_table, hierarchical_merge


def combine_catalogs(cnn_path, gp_path, tmp_path, config=None):
    """Merge the CNN, GP, and DLA-toolkit catalogs into one combined Table.

    Parameters
    ----------
    cnn_path, gp_path, tmp_path : str
        FITS paths for the three finders. Each must hold its catalog in HDU 1
        with at least ``TARGETID``, ``Z_DLA`` and ``NHI`` columns, plus the
        finder-specific diagnostics used downstream (CNN: ``DLA_CONFIDENCE``;
        GP: ``P_DLA``, ``DLAFLAG``; TMP: ``DELTACHI2``). See the per-finder
        column maps in ``reference_paul_match/QUICKSTART.md``.
    config : CombineConfig, optional
        Tunables (defaults reproduce the original exactly).

    Returns
    -------
    astropy.table.Table
        One row per unique DLA system, columns ordered CNN, GP, TMP + flags.
    """
    config = config or CombineConfig()

    cats = {
        "CNN": prepare_catalog(load_catalog(cnn_path), "CNN"),
        "GP": prepare_catalog(load_catalog(gp_path), "GP"),
        "TMP": prepare_catalog(load_catalog(tmp_path), "TMP"),
    }

    ordered = [(cats[suf], suf) for suf in config.hierarchy]
    merged = hierarchical_merge(ordered, config.velocity_tolerance)
    return finalize_table(merged, finders=config.FINDERS, fill_value=config.fill_value)


def write_catalog(table, out_path, argv=None):
    """Write the combined table to a FITS file (PrimaryHDU + ``DLACAT`` table).

    The provenance header keys (AUTHOR/CREATED/COMMAND) are run-dependent and
    are *not* part of the science output. Uses a timezone-aware timestamp
    (the original's ``datetime.utcnow()`` is deprecated on Python >= 3.12)."""
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    primary = fits.PrimaryHDU()
    result = fits.BinTableHDU(table, name="DLACAT")
    result.header["AUTHOR"] = (getpass.getuser(), "Username of the creator")
    result.header["CREATED"] = (datetime.now(timezone.utc).isoformat(), "Creation date")
    result.header["COMMAND"] = (" ".join(argv) if argv else "", "Command used to generate file")
    fits.HDUList([primary, result]).writeto(out_path, overwrite=True)
