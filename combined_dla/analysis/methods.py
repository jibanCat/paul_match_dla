"""Per-finder + combined detection loaders, with the documented method cuts.

Cuts (from the reference cddf_method_compare.py):
  GP            : DLAFLAG==0 & P_DLA>0.99
  DLA-toolkit   : DELTACHI2 > dt_dc2  (default 0.05 — count-matches GP on matterhorn v0)
  CNN           : ABSORBER_TYPE != 'LYB' (DLA+SUBDLA) & DLA_CONFIDENCE > cnn_conf
  Combined,paper: GP detected AND confirmed by Template OR CNN; GP NHI/z adopted
                  (the arXiv:2503.14740 Eq.11 concordance — a GP subset, the
                  default combined curve). See ``load_combined_paper``.
  Combined,union: union of the three method selections (per system), NHI/z
                  coalesced GP -> TMP -> CNN. See ``load_combined``.

Each loader returns ``(targetid, z_dla, nhi)`` as int64/float/float arrays
(``nhi`` is log10 N_HI). Read with astropy (the paul_match convention) — no
fitsio.
"""
import numpy as np
from astropy.table import Table


def _col(t, name):
    return np.asarray(t[name])


def _absorber_type(t, col="ABSORBER_TYPE"):
    """Return ABSORBER_TYPE as stripped str array (FITS 'A' may be bytes/padded)."""
    a = np.asarray(t[col])
    if a.dtype.kind == "S":
        a = np.char.decode(a, "ascii", "ignore")
    return np.char.strip(a.astype(str))


def load_gp(path):
    """GP DLA detections passing ``DLAFLAG==0 & P_DLA>0.99``.

    Returns ``(targetid[int64], z_dla[float], nhi[float, log10 N_HI])``.
    Requiring ``DLAFLAG==0`` (all bits clear) also drops BALs, which carry a
    nonzero DLAFLAG bit.
    """
    t = Table.read(path)
    keep = (_col(t, "DLAFLAG") == 0) & (_col(t, "P_DLA") > 0.99)
    return (_col(t, "TARGETID")[keep].astype(np.int64),
            _col(t, "Z_DLA")[keep].astype(float),
            _col(t, "NHI")[keep].astype(float))


def load_dlatoolkit(path, dt_dc2=0.05):
    """DLA-toolkit/Template detections passing ``DELTACHI2 > dt_dc2``.

    Returns ``(targetid[int64], z_dla[float], nhi[float, log10 N_HI])``. The
    default ``dt_dc2=0.05`` count-matches GP on matterhorn v0; the DR1 paper
    (Brodzeller+2025, Table 2) uses reduced-chi2 ``Δχ²_r > 0.03``, but matterhorn
    v0 DELTACHI2 is on a different scale, so the right value is catalog-version
    dependent and still to be confirmed with the catalog author (report the value
    used).
    """
    t = Table.read(path)
    keep = _col(t, "DELTACHI2") > dt_dc2
    return (_col(t, "TARGETID")[keep].astype(np.int64),
            _col(t, "Z_DLA")[keep].astype(float),
            _col(t, "NHI")[keep].astype(float))


def load_cnn(path, cnn_conf=0.5):
    """CNN detections passing ``ABSORBER_TYPE != 'LYB' & DLA_CONFIDENCE > cnn_conf``.

    Returns ``(targetid[int64], z_dla[float], nhi[float, log10 N_HI])``. SUBDLAs
    are kept (only Lyβ absorbers are excluded); the curve is sensitive to
    ``cnn_conf`` (raise toward 0.9 for purity), so report the value used.
    """
    t = Table.read(path)
    keep = (_absorber_type(t) != "LYB") & (_col(t, "DLA_CONFIDENCE") > cnn_conf)
    return (_col(t, "TARGETID")[keep].astype(np.int64),
            _col(t, "Z_DLA")[keep].astype(float),
            _col(t, "NHI")[keep].astype(float))


def load_combined(path, dt_dc2=0.05, cnn_conf=0.5):
    """Union of the three method selections from a combined catalog (one row per
    unique system), with NHI/z coalesced GP -> TMP -> CNN among the finders whose
    own selection passes."""
    t = Table.read(path)

    gp_ok = (_col(t, "IS_DLA_GP") == 1) & (_col(t, "DLAFLAG_GP") == 0) & (_col(t, "P_DLA_GP") > 0.99)
    dt_ok = (_col(t, "IS_DLA_TMP") == 1) & (_col(t, "DELTACHI2_TMP") > dt_dc2)
    cnn_ok = (_col(t, "IS_DLA_CNN") == 1) & (_absorber_type(t) != "LYB") & (_col(t, "DLA_CONFIDENCE_CNN") > cnn_conf)
    any_ok = gp_ok | dt_ok | cnn_ok

    # coalesce: prefer GP, then TMP, then CNN (only among passing finders)
    z = np.where(gp_ok, _col(t, "Z_DLA_GP"),
                 np.where(dt_ok, _col(t, "Z_DLA_TMP"), _col(t, "Z_DLA_CNN"))).astype(float)
    nhi = np.where(gp_ok, _col(t, "NHI_GP"),
                   np.where(dt_ok, _col(t, "NHI_TMP"), _col(t, "NHI_CNN"))).astype(float)

    return (_col(t, "TARGETID")[any_ok].astype(np.int64), z[any_ok], nhi[any_ok])


def load_combined_paper(path, gp_pdla=0.99, dt_dc2=0.03, cnn_conf=0.6, exclude_lyb=True):
    """The **paper** combined-catalog cut (arXiv:2503.14740, Eq. 11 / Fig. 8).

    A system is included iff **GP detects it** (``DLAFLAG==0 & P_DLA>gp_pdla``)
    **AND it is confirmed** by the Template (``DELTACHI2>dt_dc2``) **or** the CNN
    (``DLA_CONFIDENCE>cnn_conf``). The **GP** redshift and N_HI are adopted for all
    detections. This is a *concordance* (a GP-anchored subset), NOT the union — it
    raises purity above GP alone at a small completeness cost, reproducing the
    paper's combined-catalog logic. Per-finder values present in the same row mean
    that finder matched the GP system within the catalog's build tolerance
    (3000 km/s default; pass an 800 km/s combined catalog for the tighter match).
    """
    t = Table.read(path)
    # Build boolean per-finder "passes its cut" masks. The Template/CNN masks
    # are named *_pass (not tmp_conf/cnn_conf) so they do NOT shadow the float
    # threshold parameters dt_dc2/cnn_conf, which must stay readable below.
    gp_ok = (_col(t, "IS_DLA_GP") == 1) & (_col(t, "DLAFLAG_GP") == 0) & (_col(t, "P_DLA_GP") > gp_pdla)
    tmp_pass = (_col(t, "IS_DLA_TMP") == 1) & (_col(t, "DELTACHI2_TMP") > dt_dc2)
    cnn_pass = (_col(t, "IS_DLA_CNN") == 1) & (_col(t, "DLA_CONFIDENCE_CNN") > cnn_conf)
    if exclude_lyb:
        cnn_pass &= _absorber_type(t) != "LYB"

    # GP detection REQUIRED, confirmed by Template OR CNN.
    keep = gp_ok & (tmp_pass | cnn_pass)
    # GP detection is required, so NHI_GP / Z_DLA_GP are real (never the -1 fill)
    return (_col(t, "TARGETID")[keep].astype(np.int64),
            _col(t, "Z_DLA_GP")[keep].astype(float),
            _col(t, "NHI_GP")[keep].astype(float))
