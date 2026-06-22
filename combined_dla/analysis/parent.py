"""Common parent sightline sample + absorption path length ΔX.

Faithful port of the parent/restrict bookkeeping in the reference
``cddf_method_compare.py``: the GP-processed sightlines (``*_parent_v3.npz``
cache: ``tid, zq, mn, mx, snr``) restricted to ``SNR>snr_min`` & non-BAL, with a
full or Lyα-only search window. The SAME ΔX is shared by every method so curve
differences are purely differences in detections, not path bookkeeping.
"""
import os

import numpy as np
from astropy.table import Table

from .cddf import lya_blue_edge
from .pathlength import OMEGA_M, AbsorptionDistance, total_DeltaX_in_zbins


class ParentSample:
    """Per-sightline search windows + the shared ΔX(z)."""

    def __init__(self, cache_npz, bal_fits, lya=False, snr_min=2.0, omega_m=OMEGA_M):
        """Build the parent sightline sample and its search windows.

        Parameters
        ----------
        cache_npz : str
            Precomputed parent cache (``matterhorn_parent_v3.npz``) with arrays
            ``tid`` (TARGETID), ``zq`` (QSO redshift), ``mn``/``mx`` (full
            forest search-window redshift bounds) and ``snr`` (the
            ``SNR_REDSIDE`` of each sightline). Provenance is documented in
            ``data/cddf_dndx_analysis/data/DATA_PROVENANCE.txt``.
        bal_fits : str
            BAL catalog FITS; its ``TARGETID``s are excluded (non-BAL parent).
        lya : bool, optional
            If True, raise each blue search edge to the QSO Lyβ line
            (Lyα-only window); otherwise use the full forest (``mn``).
        snr_min : float, optional
            Minimum ``SNR_REDSIDE`` for a sightline to enter the parent
            (default 2.0, matching the reference selection).
        omega_m : float, optional
            Matter density for ΔX (default :data:`OMEGA_M`).
        """
        P = np.load(cache_npz)
        self.tid = np.asarray(P["tid"], dtype=np.int64)
        self.zq = np.asarray(P["zq"], dtype=float)
        self.mn = np.asarray(P["mn"], dtype=float)
        self.mx = np.asarray(P["mx"], dtype=float)
        self.snr = np.asarray(P["snr"], dtype=float)
        self.snr_min = float(snr_min)
        self.lya = bool(lya)
        self.omega_m = float(omega_m)

        bal = np.unique(np.asarray(Table.read(bal_fits)["TARGETID"], dtype=np.int64))
        not_bal = ~np.isin(self.tid, bal)

        # blue search edge: full window (mn) or Lyα-only (QSO Lyβ emission)
        self.wlo = lya_blue_edge(self.mn, self.zq) if lya else self.mn
        self.keepS = (self.snr > self.snr_min) & not_bal & (self.mx > self.wlo)

        # sorted views for fast per-detection restrict()
        order = np.argsort(self.tid)
        self._st = self.tid[order]
        self._swlo = self.wlo[order]
        self._smx = self.mx[order]
        self._ssn = self.snr[order]
        self._snb = not_bal[order]

        self.n_parent = int(self.keepS.sum())

    def delta_X(self, zbins):
        """Return ``(Xz, X_full)``: ΔX per z-bin and its sum over ``zbins``."""
        Xc = AbsorptionDistance(zmax=float(self.mx.max()), Omega_m=self.omega_m)
        Xz = total_DeltaX_in_zbins(zbins, self.wlo[self.keepS], self.mx[self.keepS], Xc)
        return Xz, float(Xz.sum())

    def restrict(self, tid, z, nhi):
        """Keep detections whose sightline is in the parent (SNR>min, non-BAL)
        and whose redshift falls in that sightline's window. Returns ``(z, nhi)``."""
        tid = np.asarray(tid, dtype=np.int64)
        z = np.asarray(z, dtype=float)
        nhi = np.asarray(nhi, dtype=float)
        st = self._st
        # Map each detection's TARGETID into the TID-sorted parent arrays via
        # binary search. ``st[pos] == tid`` confirms the sightline is actually in
        # the parent (searchsorted returns an insertion point even for misses;
        # the clip keeps it in range). A detection is kept only if its sightline
        # passes SNR>min and non-BAL AND its redshift lies inside that
        # sightline's search window [wlo, mx] (inclusive bounds).
        pos = np.clip(np.searchsorted(st, tid), 0, len(st) - 1)
        keep = ((st[pos] == tid) & (self._ssn[pos] > self.snr_min) & self._snb[pos]
                & (z >= self._swlo[pos]) & (z <= self._smx[pos]))
        return z[keep], nhi[keep]


def resolve_data_dir(data_dir=None):
    """Locate the analysis cache dir (``data/cddf_dndx_analysis/data``)."""
    if data_dir:
        return data_dir
    env = os.environ.get("CDDF_DATA_DIR")
    if env:
        return env
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(os.path.dirname(here))
    return os.path.join(repo, "data", "cddf_dndx_analysis", "data")
