# paul_match — Combined DESI DLA catalog (CNN + GP + DLA-toolkit)

Tools to **combine three DESI DLA-finder catalogs** (CNN, Gaussian-Process, and
DLA-toolkit/Template) into one catalog of unique DLA systems, following
[arXiv:2503.14740](https://arxiv.org/pdf/2503.14740) (DESI DR2 Lyα DLA VAC), and
to plot the resulting **CDDF / dN/dX** population statistics.

Original merge scripts by **Molly Wolfson & Paul Martini**.

## Where to start

| You want to… | Go to |
|---|---|
| Understand what the merge does + how it differs from the paper | [`reference_paul_match/README.md`](reference_paul_match/README.md) |
| Reproduce a combined catalog from `data/`, step by step | [`reference_paul_match/QUICKSTART.md`](reference_paul_match/QUICKSTART.md) |
| Run the **original** reference merge on `data/` with one command | [`run_reference.py`](run_reference.py) (`python run_reference.py`) |
| Use the refactored, unit-tested library (same science, easier to use) | [`combined_dla/`](combined_dla/) |
| Run the CDDF / dN/dX analysis (3 finders + combined) | [`combined_dla/analysis/`](combined_dla/analysis/) |

## Layout

```
reference_paul_match/   frozen original scripts (do not edit) + docs
combined_dla/           refactored, tested package + CLI + CDDF/dN/dX analysis
tests/                  unit tests + golden regression (refactor ≡ original)
data/                   read-only finder catalogs + analysis caches (gitignored)
outputs/                writable scratch for catalogs + figures (gitignored)
```

> **Read-only by contract:** never modify anything under `reference_paul_match/`
> (the `.py` files) or `data/`. All generated files go to `outputs/`.

## Tests

```bash
python -m pytest tests/ -m "not slow"   # 43 fast tests — no data/ needed (synthetic fixtures)
python -m pytest tests/                 # + 5 slow tests — need data/ (skip gracefully if absent)
```

The fast tests validate the merge, matching, and CDDF/dN/dX math independently.
The slow tests need the full `data/` (finder catalogs + analysis caches): two
prove the refactor is byte-identical to the original, three validate the analysis
ΔX/counts against the reference. `data/` is gitignored and user-supplied (DESI
catalogs + caches under `data/cddf_dndx_analysis/`); without it the fast tests and
both CLIs' `--help` still work.
