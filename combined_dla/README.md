# `combined_dla` — refactored DLA-catalog combiner (+ CDDF/dN/dX analysis)

A modular, unit-tested reimplementation of
[`reference_paul_match/match_dla_cats.py`](../reference_paul_match/README.md).
**Science-identical** to the original — the golden regression
([`tests/test_regression_golden.py`](../tests/test_regression_golden.py)) asserts
byte-for-byte equal table data on the real `data/` inputs at both 3000 and
800 km/s — but split into small, testable units with tunable knobs.

## Install / requirements

Pure `numpy` + `astropy` (what the original uses). No `fitsio`, no NERSC stack.
Nothing to install — run from the repo root so `import combined_dla` resolves.

```bash
python -c "import numpy, astropy; print('ok')"
```

## CLI (drop-in for the original)

```bash
python -m combined_dla \
    --cnn_catalog data/CNN/dlacat_afterburner.fits \
    --gp_catalog  data/GP/dlacat-matterhorn-main-dark.fits \
    --tmp_catalog data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits \
    --out_catalog outputs/combined_3000.fits \
    --velocity_tolerance 3000.       # 3000 (default) or 800
    # --hierarchy CNN,GP,TMP         # anchoring order (a permutation of CNN,GP,TMP)
```

## Library

```python
from combined_dla import combine_catalogs, CombineConfig, write_catalog

table = combine_catalogs(cnn_path, gp_path, tmp_path,
                         CombineConfig(velocity_tolerance=800.))
write_catalog(table, "outputs/combined_800.fits")
```

`combine_catalogs` returns an `astropy.table.Table` (one row per unique DLA
system); each finder's values sit side-by-side with `IS_DLA_*` membership flags.
The merge applies **no** confidence/NHI cut — select downstream via the preserved
diagnostics (`P_DLA_GP`, `DELTACHI2_TMP`, `DLA_CONFIDENCE_CNN`) and flags.

## Modules

| module | responsibility |
|---|---|
| `config.py` | `CombineConfig` — `velocity_tolerance`, `hierarchy`, `fill_value` |
| `io.py` | `load_catalog`, `prepare_catalog` (rename + `dla_id`) |
| `matching.py` | `calc_redshift_tolerance`, `find_best_matches` (one-to-one, NHI tie-break) |
| `merge.py` | `hierarchical_merge` (ordered tiers), `finalize_table` (flags/coalesce/order) |
| `pipeline.py` | `combine_catalogs`, `write_catalog` |
| `cli.py` / `__main__.py` | the `python -m combined_dla` entry point |
| `analysis/` | CDDF / dN/dX comparison (see [`analysis/README.md`](analysis/README.md)) |

## Tunable knobs (defaults = original behavior)

- **`velocity_tolerance`** (km/s): matching window `dz = vtol·(1+z)/c`.
- **`hierarchy`**: row-anchoring order of the finders. The output **schema is
  invariant** (always CNN, GP, TMP + flags); only which finder anchors a
  co-detected system changes. Each finder's total detections is preserved for
  any order (`sum(IS_DLA_<F>) == n_detections(<F>)`).
- **`fill_value`**: sentinel for missing per-finder `Z_DLA*/NHI*` (default -1.0).

## Tests

```bash
python -m pytest tests/ -m "not slow"   # fast unit tests (~1s)
python -m pytest tests/                 # + golden regression on data/ (~2 min)
```

What they cover: redshift-tolerance + best-match logic (same-sightline, window,
NHI tie-break, greedy one-to-one); prepare/merge/finalize units; the
hierarchy-variation invariant; and the full original-vs-refactor equivalence on
`data/`.
