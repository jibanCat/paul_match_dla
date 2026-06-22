"""Stage-C integration tests on the real data/ caches (slow; skip if absent).

The strongest "matches the reference code" guarantees:
  * the parent ΔX from our pipeline == the vendored CDDF_analysis computation,
    reproducing cddf_method_compare.py's exact ΔX bookkeeping;
  * GP's in-window detection count reproduces the value in GP's independently
    produced diagnostics (data/GP/.../summary.tsv: baseline_absorbers = 913692);
  * the combined catalog is a true union (>= any single finder).
"""
import os

import numpy as np
import pytest
from astropy.table import Table

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADATA = os.path.join(REPO, "data/cddf_dndx_analysis/data")
VLIB = os.path.join(REPO, "data/cddf_dndx_analysis/cddf_lib")
CACHE = os.path.join(ADATA, "matterhorn_parent_v3.npz")
BAL = os.path.join(ADATA, "matterhorn_bal_cat_bici_gt0.fits")
GP = os.path.join(REPO, "data/GP/dlacat-matterhorn-main-dark.fits")
CNN = os.path.join(REPO, "data/CNN/dlacat_afterburner.fits")
TMP = os.path.join(REPO, "data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits")
COMBINED = os.path.join(REPO, "outputs/golden/combined_matterhorn_3000.fits")

ZBINS = np.round(np.arange(2.0, 4.4 + 1e-9, 0.2), 3)
_have = os.path.exists(CACHE) and os.path.exists(BAL) and os.path.isdir(VLIB)


@pytest.mark.slow
@pytest.mark.skipif(not _have, reason="analysis caches / vendored lib not present")
def test_parent_deltaX_matches_vendored_reference():
    import sys
    sys.path.insert(0, VLIB)
    from CDDF_analysis.cddf_mock import (
        AbsorptionDistance as VAbs,
        total_DeltaX_in_zbins as v_total,
    )
    from combined_dla.analysis.parent import ParentSample

    parent = ParentSample(CACHE, BAL, lya=False, snr_min=2.0)
    Xz, Xfull = parent.delta_X(ZBINS)

    # verbatim reproduction of the reference's ΔX (cddf_method_compare.py:108-116)
    P = np.load(CACHE)
    tid, mn, mx, snr = P["tid"], P["mn"], P["mx"], P["snr"]
    bal = np.unique(np.asarray(Table.read(BAL)["TARGETID"]).astype(np.int64))
    keepS = (snr > 2) & (~np.isin(tid, bal)) & (mx > mn)
    Xc = VAbs(zmax=float(mx.max()), Omega_m=0.279)
    Xz_ref = v_total(ZBINS, mn[keepS], mx[keepS], Xc)

    assert parent.n_parent == int(keepS.sum())
    assert np.allclose(Xz, Xz_ref, rtol=1e-10, atol=0)
    assert np.isclose(Xfull, float(Xz_ref.sum()), rtol=1e-10)


@pytest.mark.slow
@pytest.mark.skipif(not (_have and os.path.exists(GP)), reason="GP catalog not present")
def test_gp_in_window_count_reproduces_diagnostics_baseline():
    from combined_dla.analysis import methods as M
    from combined_dla.analysis.parent import ParentSample

    parent = ParentSample(CACHE, BAL, lya=False, snr_min=2.0)
    t, z, nhi = M.load_gp(GP)
    z, nhi = parent.restrict(t, z, nhi)
    # GP DLAFLAG==0 already self-excludes BALs -> equals the diagnostics baseline
    assert len(z) == 913692


@pytest.mark.slow
@pytest.mark.skipif(not (_have and os.path.exists(COMBINED) and os.path.exists(GP)
                         and os.path.exists(CNN) and os.path.exists(TMP)),
                    reason="combined/finder catalogs not present")
def test_combined_is_a_union_of_the_finders():
    from combined_dla.analysis import methods as M
    from combined_dla.analysis.parent import ParentSample

    parent = ParentSample(CACHE, BAL, lya=False, snr_min=2.0)

    def n203(loaded):
        t, z, nhi = loaded
        z, nhi = parent.restrict(t, z, nhi)
        return int((nhi >= 20.3).sum())

    n_gp = n203(M.load_gp(GP))
    n_cnn = n203(M.load_cnn(CNN, 0.5))
    n_tmp = n203(M.load_dlatoolkit(TMP, 0.05))
    n_comb = n203(M.load_combined(COMBINED, 0.05, 0.5))

    # the union must be at least as large as any single finder, and no larger
    # than their sum (overlaps are merged into single systems)
    assert n_comb >= max(n_gp, n_cnn, n_tmp)
    assert n_comb <= n_gp + n_cnn + n_tmp
