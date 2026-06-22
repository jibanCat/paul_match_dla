"""Hierarchical one-to-one merge + finalization.

Generalizes the original's CNN→GP→TMP assembly (``match_dla_cats.py:198``) into a
loop over an *ordered* list of prepared finders, and ports the finalize step
(``:240``: IS_DLA flags, -1 fill, cross-flags, RA/DEC coalesce, column reorder).
For the default order ``(CNN, GP, TMP)`` this is output-identical to the original
(see the golden regression in ``tests/``).
"""
import itertools

import numpy as np
from astropy.table import join, vstack


def _maskarray(col):
    """Boolean mask for a (possibly non-masked) column."""
    return np.ma.getmaskarray(np.ma.asarray(col))


def _id_col(suffix):
    """Name of the per-finder row-id column added by ``prepare_catalog``
    (``dla_id_cnn``/``dla_id_gp``/``dla_id_tmp``); the one-to-one bookkeeping
    key used to track which detections have already been consumed."""
    return f"dla_id_{suffix.lower()}"


def hierarchical_merge(catalogs, vtol):
    """Merge prepared finder catalogs into unique DLA systems.

    Parameters
    ----------
    catalogs : list[tuple[Table, str]]
        Prepared ``(table, suffix)`` pairs in **anchoring order**. Tier ``i``
        claims its detections, matches each later tier's *remaining* detections,
        and consumes the matched secondary ids so later tiers can't reuse them.
    vtol : float
        Velocity tolerance (km/s) passed to :func:`find_best_matches`.

    Returns
    -------
    Table
        Outer-``vstack`` of the per-tier system tables (pre-finalization).
    """
    from .matching import find_best_matches

    used = {suf: set() for _, suf in catalogs}
    systems = []
    n = len(catalogs)

    for i, (cat_i, suf_i) in enumerate(catalogs):
        rem_i = cat_i[~np.isin(cat_i[_id_col(suf_i)], list(used[suf_i]))] if used[suf_i] else cat_i
        sys_i = rem_i.copy()

        for j in range(i + 1, n):
            cat_j, suf_j = catalogs[j]
            rem_j = cat_j[~np.isin(cat_j[_id_col(suf_j)], list(used[suf_j]))] if used[suf_j] else cat_j

            best = find_best_matches(rem_i, rem_j, suf_i, suf_j, vtol)
            if len(best) > 0:
                sys_i = join(sys_i, best, keys=_id_col(suf_i), join_type="left")
                # Consume the matched secondary ids: once tier i claims a tier-j
                # detection, record its dla_id in ``used[suf_j]`` so every later
                # tier filters it out (``rem_j`` above) and cannot re-emit it as
                # its own system. This is what enforces one-to-one ACROSS tiers
                # and makes the merge anchoring-order dependent while keeping the
                # detection count invariant.
                col = _id_col(suf_j)
                if col in sys_i.colnames:
                    vals = np.asarray(sys_i[col])[~_maskarray(sys_i[col])]
                    used[suf_j].update(vals.tolist())

        systems.append(sys_i)

    return vstack(systems, join_type="outer")


def _get_ordered_finder_cols(table, suffix):
    """Finder columns in a stable display order (Z, Z_ERR, NHI, NHI_ERR/STD,
    then the rest alphabetically). Port of the original helper."""
    ordered = []
    finder_cols = [c for c in table.colnames if f"_{suffix}" in c and "IS_DLA" not in c]
    for name in (f"Z_DLA_{suffix}", f"Z_DLA_ERR_{suffix}",
                 f"NHI_{suffix}", f"NHI_ERR_{suffix}", f"NHI_STD_{suffix}"):
        if name in finder_cols:
            ordered.append(name)
    ordered.extend(sorted(c for c in finder_cols if c not in ordered))
    return ordered


def finalize_table(final_table, finders=("CNN", "GP", "TMP"), fill_value=-1.0,
                   prefix_cols=("TARGETID", "TARGET_RA", "TARGET_DEC", "Z_QSO",
                                "S2N", "SNR_FOREST", "SNR_REDSIDE")):
    """Build IS_DLA flags, fill missing per-finder values, coalesce RA/DEC, drop
    bookkeeping columns, and reorder. Port of ``match_dla_cats.py`` step 3.

    Conventions worth knowing downstream:

    * ``IS_DLA_<F>`` is 1 where finder ``F`` contributed a real detection to the
      row (its ``Z_DLA_<F>`` is unmasked), else 0.
    * Missing per-finder ``Z_DLA*``/``NHI*`` are replaced by ``fill_value``
      (``-1`` by default): an impossible redshift / log N_HI, so any consumer
      can treat ``-1`` as "this finder did not detect this system" and gate on
      ``IS_DLA_<F>`` before using a finder's values.
    * ``prefix_cols`` are the per-sightline (finder-shared) columns placed first.

    Returns a new, reordered table (prefix, other pass-through, per-finder
    blocks CNN/GP/TMP, then the IS_DLA flag columns)."""
    # IS_DLA_<F> from the presence (non-mask) of that finder's Z_DLA; fill -1
    for suffix in finders:
        final_table[f"IS_DLA_{suffix}"] = (~_maskarray(final_table[f"Z_DLA_{suffix}"])).astype(np.int16)
        for col in list(final_table.colnames):
            if f"Z_DLA_{suffix}" in col or f"NHI_{suffix}" in col:
                if hasattr(final_table[col], "filled"):
                    final_table[col].fill_value = fill_value
                    final_table[col] = final_table[col].filled()

    # cross-match flags for each finder pair (CNN_GP, CNN_TMP, GP_TMP)
    for a, b in itertools.combinations(finders, 2):
        final_table[f"IS_DLA_{a}_{b}"] = (
            (final_table[f"IS_DLA_{a}"] == 1) & (final_table[f"IS_DLA_{b}"] == 1)
        ).astype(np.int16)

    # drop temporary bookkeeping columns
    for col in list(final_table.colnames):
        if "dla_id" in col or col.startswith("delta_"):
            final_table.remove_column(col)

    # Coalesce coordinates: CNN carries TARGET_RA/TARGET_DEC, GP/TMP carry
    # RA/DEC. A system anchored to GP/TMP would otherwise have a masked
    # TARGET_RA/DEC, so fill those holes from RA/DEC, then drop the RA/DEC
    # duplicates to leave a single coordinate pair per row.
    if "TARGET_RA" in final_table.colnames and "RA" in final_table.colnames:
        fill_mask = _maskarray(final_table["TARGET_RA"]) & ~_maskarray(final_table["RA"])
        final_table["TARGET_RA"][fill_mask] = final_table["RA"][fill_mask]
    if "TARGET_DEC" in final_table.colnames and "DEC" in final_table.colnames:
        fill_mask = _maskarray(final_table["TARGET_DEC"]) & ~_maskarray(final_table["DEC"])
        final_table["TARGET_DEC"][fill_mask] = final_table["DEC"][fill_mask]
    for col in [c for c in ("RA", "DEC") if c in final_table.colnames]:
        final_table.remove_column(col)

    # reorder: prefix, other, per-finder blocks, flags
    finder_blocks = []
    for suffix in finders:
        finder_blocks.extend(_get_ordered_finder_cols(final_table, suffix))
    flag_cols = sorted(c for c in final_table.colnames if "IS_DLA" in c)
    existing_prefix = [c for c in prefix_cols if c in final_table.colnames]
    categorized = set(existing_prefix + finder_blocks + flag_cols)
    other_cols = sorted(c for c in final_table.colnames if c not in categorized)

    return final_table[existing_prefix + other_cols + finder_blocks + flag_cols]
