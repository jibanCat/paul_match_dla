"""Redshift-tolerance + best-match logic.

Faithful port of ``calc_redshift_tolerance`` and ``find_best_matches`` from
``reference_paul_match/match_dla_cats.py`` (same astropy operations, same order),
so the science is unchanged.
"""
import numpy as np
from astropy.table import Table, join, unique

#: speed of light in km/s (as used by the reference code)
C_KMS = 2.99792458e5


def calc_redshift_tolerance(z, vtol=3000.0):
    """Redshift tolerance ``dz`` for a velocity tolerance ``vtol`` (km/s).

    ``dz = vtol * (1 + z) / c`` — the redshift width spanned by ``vtol`` at
    redshift ``z`` (the relativistic Doppler relation linearised for
    ``vtol << c``). ``z`` may be a scalar or array; the result is dimensionless.
    In matching the window is evaluated at the **primary** finder's redshift, so
    the tolerance is asymmetric between the two finders (preserved from the
    reference for byte-identical output)."""
    return vtol * (1.0 + np.asarray(z, dtype=float)) / C_KMS


def find_best_matches(primary_cat, secondary_cat, suffix1, suffix2, vtol):
    """For each DLA in ``primary_cat`` find the single best-matching DLA in
    ``secondary_cat``, one-to-one. 'Best' = smallest ``|Δz|`` within tolerance,
    with ``|ΔNHI|`` as the tie-break.

    Both catalogs must be *prepared* (carry ``TARGETID``, ``Z_DLA_<SUF>``,
    ``NHI_<SUF>``, ``dla_id_<suf>``). Returns the secondary's columns keyed by
    both finders' ``dla_id`` (empty :class:`~astropy.table.Table` if no match).
    """
    if len(primary_cat) == 0 or len(secondary_cat) == 0:
        return Table()

    pairs = join(primary_cat, secondary_cat, keys="TARGETID", join_type="inner")
    if len(pairs) == 0:
        return Table()

    # redshift difference + per-pair tolerance (from the primary's z)
    delta_z = np.abs(pairs[f"Z_DLA_{suffix1}"] - pairs[f"Z_DLA_{suffix2}"])
    ztol = calc_redshift_tolerance(pairs[f"Z_DLA_{suffix1}"], vtol=vtol)

    # NHI difference for tie-breaking. A non-positive N_HI is missing/invalid
    # (the catalogs use <=0 / the -1 fill as a sentinel), so it is pushed to
    # +inf: its |ΔNHI| becomes +inf and it can never win a tie against a real
    # detection. Matches the reference's deprioritisation exactly.
    nhi1 = np.where(pairs[f"NHI_{suffix1}"] > 0, pairs[f"NHI_{suffix1}"], np.inf)
    nhi2 = np.where(pairs[f"NHI_{suffix2}"] > 0, pairs[f"NHI_{suffix2}"], np.inf)
    delta_nhi = np.abs(nhi1 - nhi2)

    pairs["delta_z"] = delta_z
    pairs["delta_nhi"] = delta_nhi

    # strict ``<`` window (boundary is exclusive; pinned by the tests)
    candidates = pairs[delta_z < ztol]
    if len(candidates) == 0:
        return Table()

    # Greedy one-to-one resolution. Sort by closest z then closest NHI, then:
    #   1. first ``unique`` keeps each PRIMARY id's single best secondary;
    #   2. second ``unique`` ensures each SECONDARY id is claimed at most once
    #      (a secondary already taken by a closer primary is dropped).
    # The two-pass greedy assignment reproduces the reference's selection order.
    candidates.sort(["delta_z", "delta_nhi"])
    best_primary_matches = unique(candidates, keys=f"dla_id_{suffix1.lower()}", keep="first")
    best_unique_matches = unique(best_primary_matches, keys=f"dla_id_{suffix2.lower()}", keep="first")

    cols_to_keep = [f"dla_id_{suffix1.lower()}", f"dla_id_{suffix2.lower()}",
                    f"Z_DLA_{suffix2}", f"NHI_{suffix2}"]
    for err_col in [f"Z_DLA_ERR_{suffix2}", f"NHI_ERR_{suffix2}", f"NHI_STD_{suffix2}"]:
        if err_col in best_unique_matches.colnames:
            cols_to_keep.append(err_col)
    # keep any remaining secondary-suffixed columns (P_DLA_GP, DELTACHI2_TMP, ...)
    for c in best_unique_matches.colnames:
        if c.endswith(f"_{suffix2}") and c not in cols_to_keep:
            cols_to_keep.append(c)

    return best_unique_matches[cols_to_keep]
