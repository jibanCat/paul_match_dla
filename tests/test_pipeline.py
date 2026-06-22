"""Pipeline + config-variation tests on small synthetic FITS (fast).

Exercises load -> combine -> write end-to-end, the hierarchy knob, and config
validation. Key invariant: every finder's detection appears exactly once, so
``sum(IS_DLA_<F>) == n_detections(<F>)`` regardless of anchoring order.
"""
import numpy as np
import pytest
from astropy.table import Table

from combined_dla import CombineConfig, combine_catalogs, write_catalog
from conftest import raw_cnn, raw_finder


def _make_inputs(tmp_path):
    cnn = raw_cnn([1, 4], [2.0, 2.2], [20.5, 20.7], ra=[10.0, 40.0], dec=[1.0, 4.0])
    gp = raw_finder("GP", [1, 2, 4], [2.001, 3.0, 2.9], [20.6, 21.0, 20.4],
                    P_DLA=[1.0, 1.0, 0.9], DLAFLAG=[0, 0, 0],
                    ra=[10.0, 20.0, 40.0], dec=[1.0, 2.0, 4.0])
    tmp = raw_finder("TMP", [2, 3], [3.0005, 2.5], [21.1, 20.9],
                     DELTACHI2=[0.3, 0.4], ra=[20.0, 30.0], dec=[2.0, 3.0])
    paths = []
    for tab, name in [(cnn, "cnn"), (gp, "gp"), (tmp, "tmp")]:
        p = str(tmp_path / f"{name}.fits")
        tab.write(p, format="fits", overwrite=True)
        paths.append(p)
    return tuple(paths)  # (cnn, gp, tmp)


def test_config_rejects_non_permutation_hierarchy():
    with pytest.raises(ValueError):
        CombineConfig(hierarchy=("CNN", "GP"))
    with pytest.raises(ValueError):
        CombineConfig(hierarchy=("CNN", "GP", "XYZ"))


def test_prepare_catalog_missing_required_column_raises():
    # A catalog lacking a required science column must fail early with a clear
    # ValueError naming the finder + column, not a cryptic KeyError deep in
    # matching (regression guard for combined_dla.io.prepare_catalog).
    from combined_dla.io import prepare_catalog

    bad = Table({"TARGETID": [1, 2], "Z_DLA": [2.0, 2.5]})  # no NHI
    with pytest.raises(ValueError, match="missing required column"):
        prepare_catalog(bad, "CNN")


def test_end_to_end_small_through_fits(tmp_path):
    cnn, gp, tmp = _make_inputs(tmp_path)
    out = combine_catalogs(cnn, gp, tmp)
    assert len(out) == 5
    assert int(out["IS_DLA_CNN"].sum()) == 2  # == n CNN detections
    assert int(out["IS_DLA_GP"].sum()) == 3   # == n GP detections
    assert int(out["IS_DLA_TMP"].sum()) == 2  # == n TMP detections
    of = tmp_path / "out.fits"
    write_catalog(out, str(of), argv=["test"])
    assert Table.read(str(of)).colnames == out.colnames  # FITS round-trip stable


def test_custom_fill_value(tmp_path):
    cnn, gp, tmp = _make_inputs(tmp_path)
    out = combine_catalogs(cnn, gp, tmp, CombineConfig(fill_value=-999.0))
    tmp_only = out[(out["IS_DLA_TMP"] == 1) & (out["IS_DLA_CNN"] == 0)]
    assert len(tmp_only) >= 1
    assert np.all(np.asarray(tmp_only["Z_DLA_CNN"]) == -999.0)
    assert np.all(np.asarray(tmp_only["NHI_CNN"]) == -999.0)


def test_per_finder_diagnostics_survive(tmp_path):
    cnn, gp, tmp = _make_inputs(tmp_path)
    out = combine_catalogs(cnn, gp, tmp)
    for c in ("DLA_CONFIDENCE_CNN", "P_DLA_GP", "DLAFLAG_GP", "DELTACHI2_TMP"):
        assert c in out.colnames, c


@pytest.mark.parametrize("order", [("CNN", "GP", "TMP"), ("TMP", "GP", "CNN"), ("GP", "CNN", "TMP")])
def test_detection_counts_invariant_to_hierarchy(tmp_path, order):
    cnn, gp, tmp = _make_inputs(tmp_path)
    out = combine_catalogs(cnn, gp, tmp, CombineConfig(hierarchy=order))
    assert int(out["IS_DLA_CNN"].sum()) == 2
    assert int(out["IS_DLA_GP"].sum()) == 3
    assert int(out["IS_DLA_TMP"].sum()) == 2
    # output schema is always canonical (CNN, GP, TMP order), independent of anchoring
    assert out.colnames[0] == "TARGETID"
    assert [c for c in out.colnames if c.startswith("IS_DLA")] == [
        "IS_DLA_CNN", "IS_DLA_CNN_GP", "IS_DLA_CNN_TMP", "IS_DLA_GP", "IS_DLA_GP_TMP", "IS_DLA_TMP"]
