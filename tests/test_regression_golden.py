"""Golden regression: the refactor must reproduce the ORIGINAL merge output
byte-for-byte (table data) on the real data/ inputs.

The golden FITS were produced by the *unmodified* reference_paul_match/
match_dla_cats.py (via run_reference.py). This is the science-preservation guard:
same inputs -> identical combined catalog. Skips if data/ or golden are absent.
"""
import os

import pytest
from astropy.table import Table

from conftest import cols_equal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CNN = os.path.join(ROOT, "data/CNN/dlacat_afterburner.fits")
GP = os.path.join(ROOT, "data/GP/dlacat-matterhorn-main-dark.fits")
TMP = os.path.join(ROOT, "data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits")


def _golden(name):
    return os.path.join(ROOT, "outputs/golden", name)


@pytest.mark.slow
@pytest.mark.parametrize("vtol,golden", [
    (3000.0, "combined_matterhorn_3000.fits"),
    (800.0, "combined_matterhorn_800.fits"),
])
def test_refactor_matches_golden(tmp_path, vtol, golden):
    gpath = _golden(golden)
    if not all(os.path.exists(p) for p in (CNN, GP, TMP, gpath)):
        pytest.skip("data/ inputs or golden catalog missing")

    from combined_dla.config import CombineConfig
    from combined_dla.pipeline import combine_catalogs, write_catalog

    out = combine_catalogs(CNN, GP, TMP, CombineConfig(velocity_tolerance=vtol))
    of = tmp_path / "refactor.fits"
    write_catalog(out, str(of))

    a = Table.read(str(of))      # refactor, post FITS round-trip
    b = Table.read(gpath)        # original golden, post FITS round-trip

    assert a.colnames == b.colnames, (
        "column set/order differs:\n"
        f" only refactor: {sorted(set(a.colnames) - set(b.colnames))}\n"
        f" only golden:   {sorted(set(b.colnames) - set(a.colnames))}")
    assert len(a) == len(b), f"row count {len(a)} != {len(b)}"

    mismatched = [c for c in a.colnames if not cols_equal(a[c], b[c])]
    assert not mismatched, f"columns differ from golden: {mismatched}"
