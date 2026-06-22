"""Comparison figures: dN/dX(z) and f(N,X), with optional literature overlays."""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .cddf import cddf, dndx

#: rcParams for slide-format output: Computer-Modern (LaTeX-style) math via
#: matplotlib's "cm" mathtext font set, serif body text, and enlarged
#: fonts/lines/ticks. Applied through a local ``rc_context`` so it never leaks
#: into the default (paper) figures. Using mathtext (not ``text.usetex``) keeps
#: the LaTeX look without depending on a system TeX install or escaping the
#: unicode (Δ, α, ≥) in the titles.
_SLIDE_RC = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 18,
    "axes.titlesize": 16,
    "axes.labelsize": 24,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
    "lines.linewidth": 2.2,
    "lines.markersize": 8,
    "axes.linewidth": 1.5,
    "xtick.major.width": 1.3,
    "ytick.major.width": 1.3,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "legend.frameon": True,
}


def _overlays(kind):
    """Return a callable drawing vendored literature overlays onto the current
    axes (no-op if the vendored ``dla_data`` is unavailable)."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        repo = os.path.dirname(os.path.dirname(here))
        vlib = os.path.join(repo, "data", "cddf_dndx_analysis", "cddf_lib")
        sys.dont_write_bytecode = True  # never write __pycache__ into read-only data/
        if os.path.isdir(vlib) and vlib not in sys.path:
            sys.path.insert(0, vlib)
        from CDDF_analysis.dla_data import dla_data
    except Exception:
        return lambda: None

    if kind == "dndx":
        def draw():
            try:
                dla_data.dndx_not()
                dla_data.dndx_pro()
            except Exception:
                pass
        return draw

    def draw():
        try:
            dla_data.noterdaeme_12_data()
            dla_data.ho21_cddf(redshift=-1)
        except Exception:
            pass
    return draw


def plot_dndx(methods, Xz, zbins, out, title_extra="", overlays=True, slide=False):
    """Save a dN/dX(z) comparison figure (one curve per method).

    Parameters
    ----------
    methods : dict
        Ordered ``name -> (z, nhi, color)`` where ``z``/``nhi`` are the method's
        in-window detection redshifts and log10 N_HI, and ``color`` a matplotlib
        color. All curves are drawn for ``nhi >= 20.3`` (the DLA threshold).
    Xz : array
        Common comoving absorption path ΔX per ``zbins`` interval (shared by all
        methods, so differences are detection differences, not path bookkeeping).
    zbins : array
        Redshift bin edges.
    out : str
        Output PNG path.
    title_extra : str, optional
        Appended to the plot title (e.g. the window description).
    overlays : bool, optional
        Draw vendored literature overlays if available (default True).
    slide : bool, optional
        If True, render at presentation size: LaTeX-style (Computer Modern)
        math labels, enlarged fonts/lines, larger canvas, and higher DPI
        (see :data:`_SLIDE_RC`). Default False reproduces the paper figure.
    """
    zmid = 0.5 * (zbins[:-1] + zbins[1:])
    with matplotlib.rc_context(_SLIDE_RC if slide else {}):
        fig, ax = plt.subplots(figsize=(10.0, 7.0) if slide else (7.8, 5.6))
        for name, (z, nhi, color) in methods.items():
            _, dx, err = dndx(z, nhi, Xz, zbins, nhi_min=20.3)
            ax.errorbar(zmid, dx, yerr=err, color=color, marker="o",
                        ms=8 if slide else 4, capsize=3 if slide else 2, label=name)
        if overlays:
            plt.sca(ax)
            _overlays("dndx")()
        ax.set_xlabel(r"$z$" if slide else "z")
        ax.set_ylabel(r"$dN/dX$")
        ax.set_title("Raw dN/dX  (NHI ≥ 20.3, SNR>2 & non-BAL, common ΔX)\n" + title_extra,
                     fontsize=16 if slide else 11)
        ax.legend(fontsize=16 if slide else 8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out, dpi=200 if slide else 140)
        plt.close(fig)


def plot_cddf(methods, Xfull, logN_bins, out, title_extra="", overlays=True,
              floor_name="DLA-toolkit", slide=False):
    """Save a CDDF ``f(N,X)`` comparison figure (one curve per method).

    Parameters
    ----------
    methods : dict
        Ordered ``name -> (z, nhi, color)`` (see :func:`plot_dndx`); ``nhi`` is
        log10 N_HI.
    Xfull : float
        Total comoving absorption path ΔX over the z window (shared by all).
    logN_bins : array
        log10 N_HI bin edges for every curve except the floor case below.
    out : str
        Output PNG path.
    title_extra, overlays : see :func:`plot_dndx`.
    floor_name : str, optional
        Curves whose name starts with this string are binned from ``logN=20.1``
        (the DLA-toolkit N_HI floor) instead of ``logN_bins[0]``, reproducing the
        reference's handling of the Template catalog's lower column-density reach.
    slide : bool, optional
        If True, render at presentation size (see :func:`plot_dndx`).
    """
    with matplotlib.rc_context(_SLIDE_RC if slide else {}):
        fig, ax = plt.subplots(figsize=(10.0, 7.0) if slide else (7.6, 5.6))
        for name, (z, nhi, color) in methods.items():
            lb = np.concatenate([[20.1], logN_bins[1:]]) if name.startswith(floor_name) else logN_bins
            Nmid, fN, err = cddf(z, nhi, Xfull, lb)
            ax.errorbar(Nmid, fN, yerr=err, color=color, marker="o",
                        ms=8 if slide else 4, capsize=3 if slide else 2, label=name)
        if overlays:
            plt.sca(ax)
            _overlays("cddf")()
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(8e19, 5e22)
        ax.set_xlabel(r"$N_{\rm HI}\ [\mathrm{cm^{-2}}]$" if slide else r"$N_{HI}\ [\mathrm{cm}^{-2}]$")
        ax.set_ylabel(r"$f(N_{\rm HI},\,X)$" if slide else r"$f(N_{HI},X)$")
        ax.set_title("Raw CDDF  (NHI ≥ 20, SNR>2 & non-BAL, common ΔX)\n" + title_extra,
                     fontsize=16 if slide else 11)
        ax.legend(fontsize=16 if slide else 8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(out, dpi=200 if slide else 140)
        plt.close(fig)
