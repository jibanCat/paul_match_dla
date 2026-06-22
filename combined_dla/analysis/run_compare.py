"""CLI: raw CDDF / dN/dX comparison of CNN, GP, DLA-toolkit + the COMBINED
catalog, on a common ΔX (matterhorn parent, SNR>2 & non-BAL).

    python -m combined_dla.analysis.run_compare --out outputs/figures
    python -m combined_dla.analysis.run_compare --lya --out outputs/figures_lya

Reads the local data/ catalogs (astropy) and the parent/BAL caches under
data/cddf_dndx_analysis/data/. If the combined catalog is missing it is built
from the data/ inputs via combined_dla.combine_catalogs.
"""
import argparse
import os

import numpy as np

from . import methods as M
from .parent import ParentSample, resolve_data_dir
from .plot import plot_cddf, plot_dndx

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# Analysis binning (matches the reference cddf_method_compare convention):
# redshift 2.0-4.4 and log10 N_HI 20.0-22.6, both in 0.2-wide bins.
ZBINS = np.round(np.arange(2.0, 4.4 + 1e-9, 0.2), 3)
LOGN_BINS = np.round(np.arange(20.0, 22.6 + 1e-9, 0.2), 3)

DEFAULTS = dict(
    cnn=os.path.join(REPO, "data/CNN/dlacat_afterburner.fits"),
    gp=os.path.join(REPO, "data/GP/dlacat-matterhorn-main-dark.fits"),
    tmp=os.path.join(REPO, "data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits"),
    combined=os.path.join(REPO, "outputs/golden/combined_matterhorn_3000.fits"),
)


def _ensure_combined(path, cnn, gp, tmp, vtol=3000.0, allow_build=True):
    """Return ``path`` to the combined catalog, building it only when safe.

    If ``path`` exists, return it. If it is missing **and** ``allow_build`` is
    True (the user is using the default 3000 km/s catalog), build it from the
    three finder catalogs via :func:`combined_dla.combine_catalogs` at ``vtol``
    km/s and write it.

    If ``path`` is missing and ``allow_build`` is False — i.e. the user pointed
    ``--combined`` at a *non-default* catalog (e.g. an 800 km/s one) — raise
    instead of silently building a 3000 km/s catalog under a name that implies a
    different matching tolerance. Build that catalog explicitly first (e.g.
    ``python -m combined_dla ... --velocity_tolerance 800``) and pass it in.
    """
    if os.path.exists(path):
        return path
    if not allow_build:
        raise FileNotFoundError(
            f"--combined {path} does not exist, and auto-build is restricted to the "
            f"default {vtol:g} km/s catalog to avoid silently creating one at the wrong "
            f"velocity tolerance. Build it explicitly, e.g.:\n"
            f"  python -m combined_dla --cnn_catalog {cnn} --gp_catalog {gp} "
            f"--tmp_catalog {tmp} --out_catalog {path} --velocity_tolerance <vtol>")
    from combined_dla import CombineConfig, combine_catalogs, write_catalog
    print(f"[build] combined catalog not found; building {path} at vtol={vtol:g} km/s ...", flush=True)
    table = combine_catalogs(cnn, gp, tmp, CombineConfig(velocity_tolerance=vtol))
    write_catalog(table, path)
    return path


def build_parser():
    """Construct the ``run_compare`` argument parser (see module docstring)."""
    p = argparse.ArgumentParser(prog="combined_dla.analysis.run_compare",
                                description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cnn", default=DEFAULTS["cnn"])
    p.add_argument("--gp", default=DEFAULTS["gp"])
    p.add_argument("--tmp", default=DEFAULTS["tmp"])
    p.add_argument("--combined", default=DEFAULTS["combined"])
    p.add_argument("--data-dir", default=None, help="dir holding the *_parent_v3.npz + BAL cat")
    p.add_argument("--out", default=os.path.join(REPO, "outputs/figures"))
    p.add_argument("--lya", action="store_true", help="Lyα-only window (blue edge at QSO Lyβ)")
    p.add_argument("--cnn-conf", type=float, default=0.5,
                   help="CNN DLA_CONFIDENCE cut for the standalone CNN curve (default 0.5)")
    p.add_argument("--dt-dc2", type=float, default=0.05,
                   help="DLA-toolkit DELTACHI2 cut for the standalone curve (default 0.05 count-matches GP)")
    p.add_argument("--combined-mode", choices=["paper", "union", "both"], default="paper",
                   help="combined curve: 'paper' = GP & (TMP|CNN) concordance per arXiv:2503.14740 "
                        "(GP NHI/z adopted); 'union' = any finder; 'both' overlays both")
    p.add_argument("--paper-gp-pdla", type=float, default=0.99, help="paper combined: GP P_DLA cut")
    p.add_argument("--paper-dt-dc2", type=float, default=0.03, help="paper combined: Template DELTACHI2 cut")
    p.add_argument("--paper-cnn-conf", type=float, default=0.6, help="paper combined: CNN DLA_CONFIDENCE cut")
    p.add_argument("--no-overlays", action="store_true", help="skip literature overlays")
    p.add_argument("--slide", action="store_true",
                   help="presentation format: LaTeX-style labels, larger fonts, higher DPI "
                        "(adds a '_slide' suffix to the output filenames)")
    return p


def main(argv=None):
    """Build the common parent + ΔX, load and window each method's detections,
    and write the dN/dX + CDDF comparison figures and a summary ``.txt`` to
    ``--out``. Deterministic: no random seeds (sort/histogram only)."""
    a = build_parser().parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    data_dir = resolve_data_dir(a.data_dir)
    cache = os.path.join(data_dir, "matterhorn_parent_v3.npz")
    bal = os.path.join(data_dir, "matterhorn_bal_cat_bici_gt0.fits")

    # only auto-build the default (3000 km/s) catalog; a user-supplied --combined
    # path that is missing errors out rather than being built at the wrong vtol
    _ensure_combined(a.combined, a.cnn, a.gp, a.tmp,
                     allow_build=(os.path.abspath(a.combined) == os.path.abspath(DEFAULTS["combined"])))

    # common parent + ΔX
    parent = ParentSample(cache, bal, lya=a.lya, snr_min=2.0)
    Xz, Xfull = parent.delta_X(ZBINS)
    wtag = ("Lyα-only, " if a.lya else "") + "SNR>2 & non-BAL"
    sfx = ("_lya" if a.lya else "") + f"_{a.combined_mode}" + ("_slide" if a.slide else "")
    print(f"parent {wtag}: {parent.n_parent} sightlines | ΔX_full={Xfull:.4g}", flush=True)

    # load + restrict each method's detections to the common parent + window
    loaders = [
        (f"CNN (conf>{a.cnn_conf:g})", "C2", lambda: M.load_cnn(a.cnn, a.cnn_conf)),
        ("GP", "C0", lambda: M.load_gp(a.gp)),
        (f"DLA-toolkit (Δχ²>{a.dt_dc2:g})", "C1", lambda: M.load_dlatoolkit(a.tmp, a.dt_dc2)),
    ]
    if a.combined_mode in ("paper", "both"):
        loaders.append(("Combined (paper: GP & [TMP|CNN])", "k",
                        lambda: M.load_combined_paper(a.combined, a.paper_gp_pdla, a.paper_dt_dc2, a.paper_cnn_conf)))
    if a.combined_mode in ("union", "both"):
        loaders.append(("Combined (union)", "0.45",
                        lambda: M.load_combined(a.combined, a.dt_dc2, a.cnn_conf)))
    methods = {}
    summary = []
    for name, color, load in loaders:
        t, z, nhi = load()
        z, nhi = parent.restrict(t, z, nhi)
        methods[name] = (z, nhi, color)
        n203 = int((nhi >= 20.3).sum())
        summary.append((name, len(z), n203))
        print(f"[{name}] in parent+window: {len(z)} (NHI>=20.3: {n203})", flush=True)

    title = f"CNN vs GP vs DLA-toolkit vs Combined  ({wtag})"
    plot_dndx(methods, Xz, ZBINS, os.path.join(a.out, f"dndx_method_compare{sfx}.png"),
              title_extra=title, overlays=not a.no_overlays, slide=a.slide)
    plot_cddf(methods, Xfull, LOGN_BINS, os.path.join(a.out, f"cddf_method_compare{sfx}.png"),
              title_extra=title, overlays=not a.no_overlays, slide=a.slide)

    with open(os.path.join(a.out, f"method_compare_summary{sfx}.txt"), "w") as f:
        f.write(f"# raw CDDF/dN/dX comparison ({wtag}, common ΔX); ΔX_full(2.0-4.4)={Xfull:.6g}\n")
        f.write(f"# cuts: GP DLAFLAG==0 & P_DLA>0.99 | DLA-toolkit DELTACHI2>{a.dt_dc2} | "
                f"CNN ABSORBER_TYPE!=LYB & DLA_CONFIDENCE>{a.cnn_conf}\n")
        f.write(f"# combined mode={a.combined_mode}: paper = GP(DLAFLAG==0 & P_DLA>{a.paper_gp_pdla}) "
                f"& [TMP DELTACHI2>{a.paper_dt_dc2} | CNN DLA_CONFIDENCE>{a.paper_cnn_conf}], GP NHI/z adopted "
                f"(arXiv:2503.14740 Eq.11); union = any finder, NHI/z GP>TMP>CNN\n")
        f.write("# method\tin_window\tNHI>=20.3\n")
        for name, n, n203 in summary:
            f.write(f"{name}\t{n}\t{n203}\n")
    print(f"[done] wrote figures + summary to {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
