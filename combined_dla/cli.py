"""Command-line interface — mirrors ``match_dla_cats.py`` plus a few knobs.

    python -m combined_dla \
        --cnn_catalog data/CNN/dlacat_afterburner.fits \
        --gp_catalog  data/GP/dlacat-matterhorn-main-dark.fits \
        --tmp_catalog data/dlatoolkit/...-good.fits \
        --out_catalog outputs/combined_3000.fits \
        --velocity_tolerance 3000.
"""
import argparse
import sys
import time

from .config import CombineConfig
from .pipeline import combine_catalogs, write_catalog


def build_parser():
    """Construct the ``python -m combined_dla`` argument parser (the three
    finder catalog paths, the output path, and the merge knobs)."""
    p = argparse.ArgumentParser(
        prog="combined_dla",
        description="Merge CNN, GP, and DLA-toolkit DLA catalogs into one combined catalog.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--cnn_catalog", required=True, help="Path to the CNN DLA catalog FITS file.")
    p.add_argument("--gp_catalog", required=True, help="Path to the GP DLA catalog FITS file.")
    p.add_argument("--tmp_catalog", required=True, help="Path to the Template/DLA-toolkit FITS file.")
    p.add_argument("--out_catalog", required=True, help="Path for the output merged FITS file.")
    p.add_argument("--velocity_tolerance", type=float, default=3000.0,
                   help="Velocity matching tolerance in km/s")
    p.add_argument("--hierarchy", default="CNN,GP,TMP",
                   help="Comma-separated anchoring order (a permutation of CNN,GP,TMP)")
    return p


def main(argv=None):
    """Parse args, run :func:`combine_catalogs`, and write the merged FITS.

    ``argv`` defaults to ``sys.argv[1:]``. Returns ``0`` on success (the
    process exit code)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)

    config = CombineConfig(
        velocity_tolerance=args.velocity_tolerance,
        hierarchy=tuple(s.strip() for s in args.hierarchy.split(",")),
    )

    t0 = time.time()
    print(f"Merging (vtol={config.velocity_tolerance} km/s, hierarchy={config.hierarchy}) ...")
    table = combine_catalogs(args.cnn_catalog, args.gp_catalog, args.tmp_catalog, config)
    print(f"Found {len(table)} unique DLA systems in {time.time() - t0:.1f}s.")

    write_catalog(table, args.out_catalog, argv=["python", "-m", "combined_dla", *argv])
    print(f"Wrote {args.out_catalog}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
