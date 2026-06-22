"""CDDF / dN/dX analysis for the DESI DLA finder catalogs + combined catalog.

Self-contained (numpy/astropy/matplotlib only). The path-length math is a
faithful port of the vendored ``CDDF_analysis.cddf_mock`` (validated equal in
``tests/test_pathlength.py``), so no external library is needed at run time.
"""
from .pathlength import AbsorptionDistance, total_DeltaX_in_zbins
from .cddf import cddf, dndx, lya_blue_edge

__all__ = ["AbsorptionDistance", "total_DeltaX_in_zbins", "cddf", "dndx", "lya_blue_edge"]
