# `reference_paul_match/` — original combined-DLA matching scripts

> **This folder is frozen.** The `.py` files here are the original scripts by
> **Molly Wolfson & Paul Martini**. Do not edit them. This `README.md` and
> `QUICKSTART.md` are documentation added on top; a refactored, tested
> reimplementation lives in `../combined_dla/` (science-identical — see
> `../tests/`).

## What this code does

`match_dla_cats.py` **hierarchically merges three DESI DLA-finder catalogs** into
one "combined" catalog of unique DLA *systems*:

| finder | suffix | technique | per-finder diagnostic |
|---|---|---|---|
| CNN (Tan) | `CNN` | convolutional neural net + afterburner | `DLA_CONFIDENCE` |
| GP (Cat/jibanCat) | `GP` | Gaussian-process model evidence | `P_DLA` |
| DLA-toolkit / Template (Brodzeller) | `TMP` | quasar-eigenspectra + DLA template χ² | `DELTACHI2` |

The science follows **arXiv:2503.14740** — *Construction of the DLA Catalog for
DESI DR2 Lyα BAO* (Brodzeller, Wolfson, et al.). The other files are thin
launchers that call `match_dla_cats.py` with specific NERSC catalog paths:

- `runmatch.py` — london **mock**, vtol = 3000 km/s → `dla_mock_match.fits`
- `runmatch_lower_tol.py` — london **mock**, vtol = 800 km/s → `dla_mock_match_lower_tol.fits`
- `runmatch_data.py` — **LOA real** data, vtol = 800 km/s → `dla_data_match_lower_tol.fits`

> **Note:** these three `runmatch*.py` files hold the original authors' launch
> commands **verbatim** (a raw `python match_dla_cats.py …` shell line with NERSC
> paths), so they are *not* runnable as Python (`python runmatch.py` would raise
> `SyntaxError`) and are kept only as a historical record of how the shipped
> `*.fits` were produced. They are frozen and intentionally not edited. To
> actually run the merge on this repo's `data/`, use
> [`../run_reference.py`](../run_reference.py) or `python -m combined_dla`
> (see [`QUICKSTART.md`](QUICKSTART.md)).

The shipped `*.fits` outputs were produced from **LOA / london-mock** inputs at
NERSC. The catalogs in this repo's `data/` are the newer **matterhorn** run, so
the shipped FITS are **schema references only** — they are not reproducible from
`data/` (see [Schema consistency](#schema-consistency-datavs-the-shipped-fits)).

### The merge algorithm (as implemented)

1. **Prepare** each catalog (`match_dla_cats.py:163`): add an integer
   `dla_id_<finder>`; rename `Z_DLA→Z_DLA_<SUF>`, `Z_DLA_ERR`, `NHI`, and
   `NHI_STD` (CNN) / `NHI_ERR` (GP, TMP); rename diagnostics
   `P_DLA/DELTACHI2/DLA_CONFIDENCE/DLAFLAG → *_<SUF>` where present (each via
   `try/except`, so missing **diagnostic** columns are silently skipped). The
   **required** columns `TARGETID`, `Z_DLA`, `NHI` must be present in every input —
   their absence is not guarded and surfaces later in `find_best_matches` (`:82`).
2. **Hierarchical, one-to-one matching** (`find_best_matches`, `:69`): two
   catalogs are inner-joined on `TARGETID` (so only DLAs in the **same sightline**
   can match); a pair is a candidate if `|Δz| < dz(z)` with
   `dz = vtol·(1+z)/c` (`calc_redshift_tolerance`, `:61`); candidates are sorted
   by `(|Δz|, |ΔNHI|)` and selected **greedily one-to-one** (`unique(…, keep='first')`
   on each finder's `dla_id`). This is **deterministic** — the sort fully orders the
   candidates, so repeated runs give identical matches. Order: **CNN←GP**,
   **CNN←TMP**, then **remaining GP←TMP**,
   then **remaining TMP** stands alone (`:198`–`:235`).
3. **Finalize** (`:240`): `IS_DLA_<SUF> = 1` where that finder's `Z_DLA` is
   present; fill missing `Z_DLA*/NHI*` with `-1`; build cross-flags
   `IS_DLA_CNN_GP / CNN_TMP / GP_TMP`; coalesce `RA/DEC` (GP, TMP) into
   `TARGET_RA/DEC` (CNN); drop temp id/`delta_` columns; reorder columns.

One output **row = one unique DLA system**; it carries **all** finders' values
side-by-side (`Z_DLA_CNN`, `Z_DLA_GP`, `Z_DLA_TMP`, …) plus the `IS_DLA_*` flags.

> **Maintainer notes.** (a) The FITS header keys `AUTHOR`/`CREATED`/`COMMAND`
> (`:307`) are run-dependent (user, UTC timestamp, argv) — exclude them from any
> output comparison; only the **table data** is deterministic. (b) `CREATED` uses
> `datetime.utcnow()`, deprecated in Python ≥ 3.12 (emits a warning but still runs;
> the refactor uses the timezone-aware form). Verified working on Python 3.11.

### Output on the `data/` (matterhorn) inputs

`combined = match_dla_cats(CNN_afterburner, GP_main_dark, TMP_good)`:

| vtol | unique systems |
|---|---|
| 3000 km/s | **2,360,685** |
| 800 km/s | **2,407,345** (tighter tol → fewer merges → more rows) |

Flag census (3000 km/s): `IS_DLA_CNN` 1,482,245 · `IS_DLA_GP` 1,175,994 ·
`IS_DLA_TMP` 230,186 · `CNN∩GP` 369,242 · `CNN∩TMP` 149,852 · `GP∩TMP` 101,375 ·
**all three** 92,729.

---

## Consistency with arXiv:2503.14740

The script implements the *cross-matching* step of the paper, but it is a
**cross-match super-catalog builder**, not the paper's final curated VAC. The
following are deltas between the **paper's described method** and **this code** —
some are deliberate design choices, some are version drift over the past year.
Treat this as the audit the user asked for.

> Paper values below are from a close reading of arXiv:2503.14740; where the
> paper's main text is ambiguous (e.g. the exact DR2 *merge* tolerance lives in
> Appendix A "Relaxed Redshift Matching"), it is flagged as such. Verify against
> the published PDF before quoting in a paper.

### 1. No selection cuts — the combined catalog is a *union*, not a curated VAC
- **Code:** keeps **every** detection from **every** finder (no `P_DLA`,
  `DELTACHI2`, `DLA_CONFIDENCE`, `NHI`, or `SNR` cut). Selection is deferred to
  the user via the preserved `*_<SUF>` diagnostics and `IS_DLA_*` flags →
  2.36 M rows.
- **Paper:** applies per-finder thresholds (Table 2: DLA-toolkit `Δχ²_r > 0.03`,
  GP `P_DLA > 0.99`, CNN `DLA_CONFIDENCE > 0.6`) and reports a curated DR2
  catalog of **41,152** DLAs. (The toolkit `Δχ²_r > 0.03` and the `41,152` count
  are confirmed in the abstract; the GP/CNN thresholds are read from Table 2 —
  confirm against the published PDF before quoting.)
- **Implication:** the script's output must be thresholded downstream to match
  the paper. `../combined_dla/analysis/` applies such cuts at analysis time.

### 2. No NHI / DLA threshold
- **Code:** no `NHI` cut, so **sub-DLAs and low-NHI rows are retained** (GP
  reports `NHI` down to ~17–18; CNN labels `NHI < 20.3` as `SUBDLA`).
- **Paper:** the DLA definition is **`log₁₀ N_HI > 20.3`** throughout.

### 3. Merge hierarchy & "primary" values
- **Code:** the row-anchoring order is **CNN → GP → TMP** (CNN-first). It does
  **not** compute a single coalesced `Z_DLA`/`NHI`; it preserves
  `Z_DLA_CNN/GP/TMP` and `NHI_CNN/GP/TMP` **separately**. So "which finder is
  primary" exists only as *row anchoring*, not as a chosen science value.
- **Paper:** does not define a strict finder priority; notes GP's `N_HI` is the
  most accurate (so GP `N_HI` is "preferred" when quoting a single value).
- **Implication:** any single-value combined `N_HI`/`z` (e.g. for a combined
  CDDF) is a **downstream choice**. Our analysis uses **GP → TMP → CNN**
  coalescing (configurable), documented in `../combined_dla/analysis/`.

### 4. Matching tolerance
- **Code:** default **3000 km/s**; `runmatch_*lower_tol` use **800 km/s**.
  `dz = vtol·(1+z)/c` evaluated at the **primary** finder's `z` only
  (`calc_redshift_tolerance`, `:61`) — i.e. asymmetric, not a true relativistic
  velocity difference.
- **Paper:** the validation match to truth is `|z_pred − z_true|/(1+z_true) <
  0.01` (≈ 3000 km/s, Eq. 7); the DR1 concordance used **800 km/s**. The exact
  DR2 *merge* tolerance is in Appendix A and not restated in the main text.

### 5. Match definition & tie-breaking are implementation choices
- **Code:** matches in **redshift only**, same `TARGETID`; **greedy one-to-one**
  (`unique` on each finder's id, `keep='first'` after a `(|Δz|,|ΔNHI|)` sort);
  `N_HI` enters **only as a tie-breaker**, with a `np.where(NHI>0, NHI, inf)`
  guard (`:86`). No explicit `N_HI` matching tolerance.
- **Paper:** describes velocity-space matching; does not specify the greedy
  one-to-one resolution or the `N_HI` tie-break — these are code-level decisions.

### 6. Provenance note in the code
- `match_dla_cats.py:1` states it is *"a fast, vectorized version of the logic in
  the original `combine_catalogs` function."* That earlier `combine_catalogs` is
  **not in this folder**, so this implementation cannot be diffed against it; the
  vectorized result is taken as the reference here.

### 7. SNR / S2N availability is finder-dependent
- CNN provides only `S2N`; GP and TMP provide `SNR_FOREST` / `SNR_REDSIDE`. The
  combined output carries all three, **sparsely** — a row only has `SNR_REDSIDE`
  if a GP/TMP detection populated it. An `SNR_REDSIDE > 2` cut therefore acts
  only on GP/TMP-touched rows (the paper applies `SNR > 2` using `SNR_REDSIDE`).

---

## Schema consistency: `data/` vs the shipped FITS

The user asked whether the **CNN, Template, and GP formats are the same** across
the LOA/mock (shipped-FITS) era and the current matterhorn (`data/`) era. **The
science columns are identical and flow through the merge unchanged; the newer
matterhorn catalogs carry *extra informational columns* that simply propagate.**

- Shipped `dla_data_match.fits` (LOA): **35** columns.
  Current matterhorn merge: **44** columns. The **9 extra** all originate from
  newer per-finder columns that pass through the script's "keep everything else"
  catch-all (`final_col_order`'s `other_cols`, `:292`):
  - from **GP matterhorn**: `BAL_FLAG`, `LYBETA_FLAG`, `LYBETA_PARENT_TID`,
    `LYBETA_PARENT_Z`, `NHI_CONSISTENCY_FLAG`, `PDLA_SATURATED_FLAG`.
  - from **CNN afterburner**: `AFTERBURNER_APPLIED`, `NHI_AFTERBURNER`,
    `NHI_FINDER`.
- **`DLAFLAG` naming depends on the inputs.** In the matterhorn run only GP has
  `DLAFLAG` → it becomes **`DLAFLAG_GP`**. The shipped **mock** output instead
  has a bare **`DLAFLAG`** (older input wiring). The Template **`-good`** catalog
  has **no** `DLAFLAG` (it lives in the `-flagged` sibling).
- **CNN input variant:** the script consumes `dlacat_afterburner.fits` (not the
  plain `dlacat.fits`). CNN has **no** `Z_DLA_ERR` and **no** `SNR_*`; those
  cells are absent/`-1` for CNN-only rows. CNN uses `NHI_STD` (not `NHI_ERR`).
- **GP / TMP** use `RA/DEC` (coalesced to `TARGET_RA/DEC`); **CNN** uses
  `TARGET_RA/DEC` directly.

**Bottom line:** the formats are *compatible* — the merge is robust to the extra
columns and produces a correct combined catalog on the matterhorn `data/` — but
the **output column set is input-version-dependent**, so downstream code should
select columns by name, never by position. Full per-finder column maps are in
`QUICKSTART.md`.

---

## Files

| file | role |
|---|---|
| `match_dla_cats.py` | the merge engine (CLI). **The only file with logic.** |
| `runmatch.py`, `runmatch_lower_tol.py`, `runmatch_data.py` | NERSC launchers (mock / LOA; 3000 / 800 km/s) |
| `dla_mock_match*.fits`, `dla_data_match*.fits` | shipped outputs from LOA/mock inputs (schema reference only) |

See **`QUICKSTART.md`** to reproduce a combined catalog from this repo's `data/`.
