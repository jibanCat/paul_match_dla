"""Unit tests for catalog prep, hierarchical merge, and finalize
(combined_dla.io / combined_dla.merge)."""
import numpy as np
from astropy.table import Table

from combined_dla.io import prepare_catalog
from combined_dla.merge import hierarchical_merge, finalize_table
from conftest import raw_cnn, raw_finder


def test_prepare_cnn_renames_and_adds_id():
    out = prepare_catalog(raw_cnn([1, 2], [2.0, 2.1], [20.5, 20.6]), "CNN")
    for c in ("Z_DLA_CNN", "NHI_CNN", "NHI_STD_CNN", "DLA_CONFIDENCE_CNN", "dla_id_cnn"):
        assert c in out.colnames, c
    assert list(out["dla_id_cnn"]) == [0, 1]
    # CNN uses NHI_STD, not NHI_ERR
    assert "NHI_ERR_CNN" not in out.colnames


def test_prepare_gp_renames_diagnostics():
    gp = raw_finder("GP", [1, 2], [2.0, 2.1], [20.5, 20.6],
                    P_DLA=[1.0, 0.5], DLAFLAG=[0, 1])
    out = prepare_catalog(gp, "GP")
    for c in ("Z_DLA_GP", "Z_DLA_ERR_GP", "NHI_GP", "NHI_ERR_GP",
              "P_DLA_GP", "DLAFLAG_GP", "dla_id_gp"):
        assert c in out.colnames, c


def test_prepare_tmp_renames_deltachi2():
    tmp = raw_finder("TMP", [1], [2.0], [20.5], DELTACHI2=[0.2])
    out = prepare_catalog(tmp, "TMP")
    assert "DELTACHI2_TMP" in out.colnames and "NHI_ERR_TMP" in out.colnames


def _scenario():
    """Four sightlines exercising every merge path."""
    cnn = raw_cnn(  # s1 z2.0 (matches GP), s4 z2.2 (no GP match)
        [1, 4], [2.0, 2.2], [20.5, 20.7],
        ra=[10.0, 40.0], dec=[1.0, 4.0])
    gp = raw_finder("GP",  # s1 (match cnn), s2 (match tmp), s4 (no match: z2.9)
        [1, 2, 4], [2.001, 3.0, 2.9], [20.6, 21.0, 20.4],
        P_DLA=[1.0, 1.0, 0.9], DLAFLAG=[0, 0, 0],
        ra=[10.0, 20.0, 40.0], dec=[1.0, 2.0, 4.0])
    tmp = raw_finder("TMP",  # s2 (match gp), s3 (alone)
        [2, 3], [3.0005, 2.5], [21.1, 20.9],
        DELTACHI2=[0.3, 0.4],
        ra=[20.0, 30.0], dec=[2.0, 3.0])
    return (prepare_catalog(cnn, "CNN"),
            prepare_catalog(gp, "GP"),
            prepare_catalog(tmp, "TMP"))


def test_hierarchical_merge_row_count_and_flags():
    cnn, gp, tmp = _scenario()
    merged = hierarchical_merge([(cnn, "CNN"), (gp, "GP"), (tmp, "TMP")], vtol=3000.0)
    final = finalize_table(merged)
    # Expected unique systems: s1(CNN+GP), s4(CNN), s2(GP+TMP), s4(GP), s3(TMP) = 5
    assert len(final) == 5
    assert int(np.sum(final["IS_DLA_CNN"])) == 2
    assert int(np.sum(final["IS_DLA_GP"])) == 3
    assert int(np.sum(final["IS_DLA_TMP"])) == 2
    assert int(np.sum(final["IS_DLA_CNN_GP"])) == 1
    assert int(np.sum(final["IS_DLA_GP_TMP"])) == 1
    assert int(np.sum(final["IS_DLA_CNN_TMP"])) == 0


def test_finalize_fills_missing_with_minus_one():
    cnn, gp, tmp = _scenario()
    final = finalize_table(hierarchical_merge(
        [(cnn, "CNN"), (gp, "GP"), (tmp, "TMP")], vtol=3000.0))
    # a TMP-only system has no CNN value -> filled with -1
    tmp_only = final[(final["IS_DLA_TMP"] == 1) & (final["IS_DLA_CNN"] == 0)]
    assert len(tmp_only) >= 1
    assert np.all(np.asarray(tmp_only["Z_DLA_CNN"]) == -1.0)
    assert np.all(np.asarray(tmp_only["NHI_CNN"]) == -1.0)


def test_finalize_coalesces_ra_dec_into_target():
    cnn, gp, tmp = _scenario()
    final = finalize_table(hierarchical_merge(
        [(cnn, "CNN"), (gp, "GP"), (tmp, "TMP")], vtol=3000.0))
    assert "TARGET_RA" in final.colnames and "TARGET_DEC" in final.colnames
    assert "RA" not in final.colnames and "DEC" not in final.colnames
    # a GP/TMP-sourced row must carry its RA into TARGET_RA (no -? / masked)
    s3 = final[final["TARGETID"] == 3]
    assert np.isclose(float(s3["TARGET_RA"][0]), 30.0)


def test_finalize_column_order_prefix_then_finders_then_flags():
    cnn, gp, tmp = _scenario()
    final = finalize_table(hierarchical_merge(
        [(cnn, "CNN"), (gp, "GP"), (tmp, "TMP")], vtol=3000.0))
    cols = final.colnames
    # TARGETID leads; all IS_DLA_* flags are the trailing block
    assert cols[0] == "TARGETID"
    flag_idx = [i for i, c in enumerate(cols) if c.startswith("IS_DLA")]
    assert flag_idx == list(range(len(cols) - len(flag_idx), len(cols)))
    # no internal bookkeeping columns leak out
    assert not any("dla_id" in c or c.startswith("delta_") for c in cols)
