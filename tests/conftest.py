"""Shared test fixtures/helpers for the combined_dla test suite."""
import os
import sys

# never write __pycache__ into the read-only data/ tree when tests import the
# vendored CDDF_analysis library (data/cddf_dndx_analysis/cddf_lib)
sys.dont_write_bytecode = True

import numpy as np
from astropy.table import Table

# make the repo root importable (so `import combined_dla` works from anywhere)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def prepared(suffix, targetids, zs, nhis, ids=None):
    """Build a *prepared* per-finder mini-table (post-rename) as
    `find_best_matches` expects: TARGETID + Z_DLA_<SUF> + NHI_<SUF> + dla_id_<suf>."""
    suf = suffix
    lo = suffix.lower()
    t = Table()
    t["TARGETID"] = np.asarray(targetids, dtype=np.int64)
    t[f"Z_DLA_{suf}"] = np.asarray(zs, dtype=float)
    t[f"NHI_{suf}"] = np.asarray(nhis, dtype=float)
    t[f"dla_id_{lo}"] = np.arange(len(t)) if ids is None else np.asarray(ids)
    return t


def raw_cnn(targetids, zs, nhis, *, conf=None, ra=None, dec=None, zqso=None):
    """A *raw* CNN-style catalog (pre-prepare): base column names."""
    n = len(targetids)
    t = Table()
    t["TARGETID"] = np.asarray(targetids, dtype=np.int64)
    t["TARGET_RA"] = np.asarray(ra if ra is not None else np.zeros(n), float)
    t["TARGET_DEC"] = np.asarray(dec if dec is not None else np.zeros(n), float)
    t["Z_QSO"] = np.asarray(zqso if zqso is not None else np.full(n, 3.5), float)
    t["Z_DLA"] = np.asarray(zs, float)
    t["NHI"] = np.asarray(nhis, float)
    t["NHI_STD"] = np.full(n, 0.1)
    t["DLA_CONFIDENCE"] = np.asarray(conf if conf is not None else np.full(n, 0.5), float)
    return t


def raw_finder(suffix_cols, targetids, zs, nhis, *, ra=None, dec=None, zqso=None, **extra):
    """A *raw* GP/TMP-style catalog (RA/DEC, NHI_ERR, + named diagnostics in `extra`)."""
    n = len(targetids)
    t = Table()
    t["TARGETID"] = np.asarray(targetids, dtype=np.int64)
    t["RA"] = np.asarray(ra if ra is not None else np.zeros(n), float)
    t["DEC"] = np.asarray(dec if dec is not None else np.zeros(n), float)
    t["Z_QSO"] = np.asarray(zqso if zqso is not None else np.full(n, 3.5), float)
    t["Z_DLA"] = np.asarray(zs, float)
    t["Z_DLA_ERR"] = np.full(n, 0.01)
    t["NHI"] = np.asarray(nhis, float)
    t["NHI_ERR"] = np.full(n, 0.1)
    for k, v in extra.items():
        t[k] = np.asarray(v)
    return t


def cols_equal(a, b):
    """Dtype-tolerant column equality, NaN-aware for floats."""
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return np.allclose(a.astype(float), b.astype(float), equal_nan=True, rtol=0, atol=0)
    return np.array_equal(a, b)
