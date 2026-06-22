# `combined_dla.analysis` — CDDF / dN/dX comparison

Raw (no completeness correction) column-density distribution function `f(N,X)`
and line density `dN/dX(z)` for the three DESI DLA finders **and the combined
catalog**, on a **common absorption path ΔX**. A faithful adaptation of
`data/cddf_dndx_analysis/scripts/cddf_method_compare.py` that (a) reads the local
`data/` catalogs with **astropy** (no `fitsio`), (b) adds the **combined catalog**
as a fourth curve, and (c) ships a self-contained ΔX implementation
(`pathlength.py`) validated bit-equal to the vendored `CDDF_analysis.cddf_mock`.

## Run it

```bash
python -m combined_dla.analysis.run_compare --out outputs/figures            # full window
python -m combined_dla.analysis.run_compare --lya --out outputs/figures      # Lyα-only window
```

Outputs per run: `dndx_method_compare*.png`, `cddf_method_compare*.png`, and a
`method_compare_summary*.txt`. If the combined catalog is absent it is built from
the `data/` inputs via `combined_dla.combine_catalogs`.

Key options: `--combined-mode {paper,union,both}` (default `paper` — the
arXiv:2503.14740 concordance; see below), `--paper-gp-pdla`/`--paper-dt-dc2`/
`--paper-cnn-conf` (the paper combined thresholds, default 0.99/0.03/0.6),
`--cnn-conf` (standalone CNN curve cut, default 0.5 — raise toward 0.9 for
purity), `--dt-dc2` (standalone DLA-toolkit cut, default 0.05), `--lya`,
`--combined PATH` (combined catalog; built from `data/` if absent), `--data-dir DIR`
(holds `matterhorn_parent_v3.npz` + `matterhorn_bal_cat_bici_gt0.fits`),
`--no-overlays`.

**Inputs / what if they're missing.** The parent cache + BAL cat resolve from
`data/cddf_dndx_analysis/data/` (override with `--data-dir` or `$CDDF_DATA_DIR`);
the finder catalogs from `data/{CNN,GP,dlatoolkit}/`. If a cache or catalog is
absent the script raises a plain `FileNotFoundError` (no silent fallback). The
literature overlays load from the vendored `cddf_lib` if present and are silently
skipped otherwise (use `--no-overlays` to force-skip).

## Method (one rule that matters)

`dN/dX = N / ΔX`, with ΔX the comoving absorption path (Bahcall-Peebles
`dX/dz=(1+z)²/E(z)`, Ω_m=0.279; H₀ cancels in the ratio, so ΔX is
H₀-independent). **ΔX is restricted to the same sightline
selection as the detections** — `SNR_REDSIDE>2` & non-BAL — and to the same
search window (full, or Lyα-only with `--lya`, blue edge at the QSO Lyβ line).
All four curves share that single ΔX, so any difference is a difference in
*detections*, not path bookkeeping. `f(N,X)=count/(ΔX·ΔN)`; errors are Poisson
`sqrt(N)`.

### Method cuts

| method | selection |
|---|---|
| GP | `DLAFLAG==0 & P_DLA>0.99` (DLAFLAG bit 4 also self-excludes BALs) |
| DLA-toolkit | `DELTACHI2 > --dt-dc2` (0.05 count-matches GP on matterhorn v0; the DR1 paper uses reduced-χ² `Δχ²_r > 0.03`, Table 2 — matterhorn v0 is on a different scale) |
| CNN | `ABSORBER_TYPE != 'LYB' & DLA_CONFIDENCE > --cnn-conf` (keeps SUBDLA for the CDDF; LYB excluded) |
| **Combined** (`--combined-mode paper`, default) | the **paper concordance** (arXiv:2503.14740, Eq. 11): GP `DLAFLAG==0 & P_DLA>0.99` **AND** confirmed by Template `DELTACHI2>0.03` **or** CNN `DLA_CONFIDENCE>0.6`; **GP NHI/z adopted**. A purity-boosted *subset* of GP, **not** a union. |
| Combined (`--combined-mode union`) | union of the three method selections; NHI/z coalesced GP→TMP→CNN. Available but not the paper catalog. |

The CDDF bins the pure DLA-toolkit curve from `logN=20.1` (its N_HI floor); other
curves use `logN ∈ [20.0, 22.6]` in 0.2-dex bins. `z ∈ [2.0, 4.4)` in 0.2 bins.

> **Raw = no completeness correction.** These are method *yields* per absorption
> path, directly comparable *between methods* (shared ΔX) but not the true IGM
> dN/dX. Apply a mock-derived α(z) before quoting absolute values. The CNN curve
> is sensitive to `--cnn-conf`; report the value used.

## Modules & tests

| module | role |
|---|---|
| `pathlength.py` | `AbsorptionDistance`, `total_DeltaX_in_zbins` (port of `cddf_mock`) |
| `cddf.py` | `dndx`, `cddf`, `lya_blue_edge` estimators (Poisson errors) |
| `parent.py` | `ParentSample` — parent cache + BAL cut + shared ΔX + `restrict()` |
| `methods.py` | per-finder + `load_combined` detection loaders |
| `plot.py` | `plot_dndx`, `plot_cddf` (+ optional vendored literature overlays) |
| `run_compare.py` | the `python -m combined_dla.analysis.run_compare` CLI |

Tests (`tests/test_pathlength.py`, `test_cddf.py`, `test_analysis_integration.py`):
ΔX vs `scipy.quad` (literature math) **and** vs the vendored library (reference
code); estimator normalization + Poisson errors; and on real data — ΔX equals the
reference bookkeeping (rtol 1e-10) and the GP in-window count reproduces GP's
independently-produced `summary.tsv` baseline (913,692).
