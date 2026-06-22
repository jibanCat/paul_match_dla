"""combined_dla — refactored, tested combiner for DESI DLA finder catalogs.

A faithful, modular reimplementation of ``reference_paul_match/match_dla_cats.py``
(science-identical; see ``tests/``), plus a CDDF / dN/dX analysis subpackage.

    from combined_dla import combine_catalogs, CombineConfig
    table = combine_catalogs(cnn_path, gp_path, tmp_path, CombineConfig(velocity_tolerance=800.))
"""
from .config import CombineConfig
from .matching import calc_redshift_tolerance, find_best_matches
from .io import load_catalog, prepare_catalog
from .merge import hierarchical_merge, finalize_table
from .pipeline import combine_catalogs, write_catalog

__all__ = [
    "CombineConfig",
    "calc_redshift_tolerance",
    "find_best_matches",
    "load_catalog",
    "prepare_catalog",
    "hierarchical_merge",
    "finalize_table",
    "combine_catalogs",
    "write_catalog",
]
