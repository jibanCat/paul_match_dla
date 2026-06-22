"""Unit tests for the analysis detection loaders + parent restrict (synthetic).

Pin the combined-catalog union/coalescing precedence (GP->TMP->CNN), the
ABSORBER_TYPE byte handling, and parent.restrict() boundaries — without needing
the real data/ caches.
"""
import numpy as np
from astropy.table import Table

from combined_dla.analysis.methods import _absorber_type, load_combined, load_combined_paper
from combined_dla.analysis.parent import ParentSample


def test_absorber_type_decodes_bytes_and_strips():
    t = Table({"ABSORBER_TYPE": np.array([b"LYB   ", b"DLA", b"SUBDLA"], dtype="S6")})
    out = _absorber_type(t)
    assert list(out) == ["LYB", "DLA", "SUBDLA"]


def test_load_combined_union_and_coalescing_precedence(tmp_path):
    # sys1: GP+TMP pass  -> coalesce to GP
    # sys2: only TMP pass -> TMP   (IS_DLA_GP=0, so GP's -1 must NOT leak)
    # sys3: only CNN pass -> CNN
    # sys4: nothing passes (GP present but P_DLA<0.99) -> excluded
    t = Table()
    t["TARGETID"] = [1, 2, 3, 4]
    t["IS_DLA_GP"] = [1, 0, 0, 1]
    t["DLAFLAG_GP"] = [0, 0, 0, 0]
    t["P_DLA_GP"] = [1.0, 0.0, 0.0, 0.5]
    t["IS_DLA_TMP"] = [1, 1, 0, 0]
    t["DELTACHI2_TMP"] = [0.3, 0.3, 0.0, 0.0]
    t["IS_DLA_CNN"] = [0, 0, 1, 0]
    t["ABSORBER_TYPE"] = ["DLA", "DLA", "DLA", "DLA"]
    t["DLA_CONFIDENCE_CNN"] = [0.0, 0.0, 0.9, 0.0]
    t["Z_DLA_GP"] = [2.0, -1.0, -1.0, 2.3]
    t["Z_DLA_TMP"] = [2.5, 2.6, -1.0, -1.0]
    t["Z_DLA_CNN"] = [-1.0, -1.0, 2.7, -1.0]
    t["NHI_GP"] = [20.5, -1.0, -1.0, 20.9]
    t["NHI_TMP"] = [21.0, 21.1, -1.0, -1.0]
    t["NHI_CNN"] = [-1.0, -1.0, 20.7, -1.0]
    p = str(tmp_path / "combined.fits")
    t.write(p, format="fits", overwrite=True)

    tid, z, nhi = load_combined(p, dt_dc2=0.05, cnn_conf=0.5)
    order = np.argsort(tid)
    assert list(tid[order]) == [1, 2, 3]                 # sys4 excluded
    assert np.allclose(z[order], [2.0, 2.6, 2.7])        # GP, TMP, CNN
    assert np.allclose(nhi[order], [20.5, 21.1, 20.7])   # no -1 sentinel leaks


def test_load_combined_paper_concordance_rule(tmp_path):
    # paper cut = GP detection AND (TMP OR CNN) confirmation; GP NHI/z adopted.
    # 1: GP+TMP  -> keep   2: GP only -> drop   3: TMP+CNN, no GP -> drop
    # 4: GP+CNN  -> keep   5: GP present but P_DLA<0.99 -> drop
    t = Table()
    t["TARGETID"] = [1, 2, 3, 4, 5]
    t["IS_DLA_GP"] = [1, 1, 0, 1, 1]
    t["DLAFLAG_GP"] = [0, 0, 0, 0, 0]
    t["P_DLA_GP"] = [1.0, 1.0, 0.0, 1.0, 0.5]
    t["IS_DLA_TMP"] = [1, 0, 1, 0, 1]
    t["DELTACHI2_TMP"] = [0.3, 0.0, 0.3, 0.0, 0.3]
    t["IS_DLA_CNN"] = [0, 0, 1, 1, 0]
    t["ABSORBER_TYPE"] = ["DLA", "DLA", "DLA", "DLA", "DLA"]
    t["DLA_CONFIDENCE_CNN"] = [0.0, 0.0, 0.9, 0.9, 0.0]
    t["Z_DLA_GP"] = [2.0, 2.1, -1.0, 2.3, 2.4]
    t["NHI_GP"] = [20.5, 20.6, -1.0, 20.9, 21.0]
    p = str(tmp_path / "combined.fits")
    t.write(p, format="fits", overwrite=True)

    tid, z, nhi = load_combined_paper(p, gp_pdla=0.99, dt_dc2=0.03, cnn_conf=0.6)
    order = np.argsort(tid)
    assert list(tid[order]) == [1, 4]                  # GP-confirmed only
    assert np.allclose(z[order], [2.0, 2.3])           # GP z adopted
    assert np.allclose(nhi[order], [20.5, 20.9])       # GP NHI adopted


def test_load_combined_paper_is_subset_of_union(tmp_path):
    # the concordance is always <= the union on the same catalog
    t = Table()
    t["TARGETID"] = [1, 2]
    t["IS_DLA_GP"] = [1, 0]; t["DLAFLAG_GP"] = [0, 0]; t["P_DLA_GP"] = [1.0, 0.0]
    t["IS_DLA_TMP"] = [1, 1]; t["DELTACHI2_TMP"] = [0.3, 0.3]
    t["IS_DLA_CNN"] = [0, 0]; t["ABSORBER_TYPE"] = ["DLA", "DLA"]; t["DLA_CONFIDENCE_CNN"] = [0.0, 0.0]
    t["Z_DLA_GP"] = [2.0, -1.0]; t["Z_DLA_TMP"] = [2.5, 2.6]; t["Z_DLA_CNN"] = [-1.0, -1.0]
    t["NHI_GP"] = [20.5, -1.0]; t["NHI_TMP"] = [21.0, 21.1]; t["NHI_CNN"] = [-1.0, -1.0]
    p = str(tmp_path / "c.fits")
    t.write(p, format="fits", overwrite=True)
    n_paper = len(load_combined_paper(p)[0])   # only sys1 (GP + TMP)
    n_union = len(load_combined(p)[0])          # sys1 and sys2 (TMP passes)
    assert n_paper == 1 and n_union == 2 and n_paper < n_union


def _make_parent(tmp_path, tid, zq, mn, mx, snr, bal_tids):
    npz = str(tmp_path / "parent.npz")
    np.savez(npz, tid=np.array(tid, np.int64), zq=np.array(zq, float),
             mn=np.array(mn, float), mx=np.array(mx, float), snr=np.array(snr, float))
    bal = str(tmp_path / "bal.fits")
    Table({"TARGETID": np.array(bal_tids, np.int64)}).write(bal, format="fits", overwrite=True)
    return ParentSample(npz, bal, lya=False, snr_min=2.0)


def test_restrict_applies_membership_snr_bal_and_window(tmp_path):
    parent = _make_parent(
        tmp_path,
        tid=[10, 20, 30, 40],
        zq=[3.0, 3.0, 3.0, 3.0],
        mn=[2.0, 2.0, 2.0, 2.0],
        mx=[2.8, 2.8, 2.8, 2.8],
        snr=[2.5, 1.5, 2.5, 2.0],   # 20 too low; 40 exactly at floor (strict >2)
        bal_tids=[30],              # 30 is BAL
    )
    tid = [10, 20, 30, 40, 99, 10, 10]
    z = [2.5, 2.5, 2.5, 2.5, 2.5, 1.9, 2.9]  # last two: below/above sightline-10 window
    nhi = [20.5] * 7
    zk, nk = parent.restrict(tid, z, nhi)
    assert list(zk) == [2.5]      # only (tid=10, z=2.5) survives
    assert list(nk) == [20.5]


def test_restrict_rejects_tid_not_in_parent(tmp_path):
    parent = _make_parent(tmp_path, tid=[10], zq=[3.0], mn=[2.0], mx=[2.8], snr=[5.0], bal_tids=[])
    zk, _ = parent.restrict([999], [2.5], [20.5])
    assert len(zk) == 0
