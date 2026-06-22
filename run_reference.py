#!/usr/bin/env python
"""Convenience CLI that runs the ORIGINAL, UNMODIFIED reference merge
(`reference_paul_match/match_dla_cats.py`) on this repo's `data/` inputs.

It does NOT import or change the reference code — it shells out to it, so you run
the exact original script with sensible defaults and less typing:

    python run_reference.py                       # vtol=3000 -> outputs/golden/combined_matterhorn_3000.fits
    python run_reference.py --velocity_tolerance 800
    python run_reference.py --dry-run             # print the command, don't run

For the refactored, importable equivalent (same science, +tests) use
`python -m combined_dla` instead.
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(REPO, "reference_paul_match", "match_dla_cats.py")


def _d(*p):
    return os.path.join(REPO, *p)


DEFAULTS = dict(
    cnn=_d("data/CNN/dlacat_afterburner.fits"),
    gp=_d("data/GP/dlacat-matterhorn-main-dark.fits"),
    tmp=_d("data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits"),
)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Run the original match_dla_cats.py on data/ (reference code, unmodified).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--cnn_catalog", default=DEFAULTS["cnn"])
    ap.add_argument("--gp_catalog", default=DEFAULTS["gp"])
    ap.add_argument("--tmp_catalog", default=DEFAULTS["tmp"])
    ap.add_argument("--velocity_tolerance", type=float, default=3000.0)
    ap.add_argument("--out_catalog", default=None,
                    help="default: outputs/golden/combined_matterhorn_<vtol>.fits")
    ap.add_argument("--dry-run", action="store_true", help="print the command without running it")
    a = ap.parse_args(argv)

    if not os.path.exists(REFERENCE):
        sys.exit(f"reference script not found: {REFERENCE}")

    out = a.out_catalog or _d("outputs", "golden", f"combined_matterhorn_{int(a.velocity_tolerance)}.fits")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    cmd = [sys.executable, REFERENCE,
           "--cnn_catalog", a.cnn_catalog,
           "--gp_catalog", a.gp_catalog,
           "--tmp_catalog", a.tmp_catalog,
           "--out_catalog", out,
           "--velocity_tolerance", str(a.velocity_tolerance)]
    print("Running reference (unmodified):\n  " + " ".join(cmd) + "\n")
    if a.dry_run:
        return 0
    return subprocess.run(cmd, check=True).returncode


if __name__ == "__main__":
    raise SystemExit(main())
