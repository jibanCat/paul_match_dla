# Quick start — reproduce a combined DLA catalog (reference code)

Step-by-step guide to run the **original, unmodified** `match_dla_cats.py` on
this repo's `data/` (the matterhorn run) and read the result. For the documented
behavior and paper-consistency notes, see `README.md`. For an easier, tested API
with the same science, use the refactored package in `../combined_dla/` (see its `README.md`).

## 1. Environment

Only the standard scientific stack is needed (no `fitsio`, no NERSC software):

```
python >= 3.9   numpy   astropy   tqdm
```

These are present in the repo's working environment. To check:

```bash
python -c "import numpy, astropy, tqdm; print('ok')"
```

## 2. Inputs (read-only, in `data/`)

| arg | file | finder |
|---|---|---|
| `--cnn_catalog` | `data/CNN/dlacat_afterburner.fits` | CNN (use the **afterburner** variant) |
| `--gp_catalog`  | `data/GP/dlacat-matterhorn-main-dark.fits` | GP |
| `--tmp_catalog` | `data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits` | DLA-toolkit / Template (the **-good** variant) |

`data/` is gitignored and **read-only** — never write into it. Write outputs to
`outputs/` (gitignored scratch) instead.

## 3. Run it

From the repo root (`/home/mfho/paul_match`):

> **One-command shortcut:** `python run_reference.py` runs exactly the 3000 km/s
> command below (add `--velocity_tolerance 800` for the tight run). The explicit
> invocations are spelled out here so every argument is visible.

```bash
mkdir -p outputs/golden

# Default tolerance: 3000 km/s
python reference_paul_match/match_dla_cats.py \
    --cnn_catalog data/CNN/dlacat_afterburner.fits \
    --gp_catalog  data/GP/dlacat-matterhorn-main-dark.fits \
    --tmp_catalog data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits \
    --out_catalog outputs/golden/combined_matterhorn_3000.fits \
    --velocity_tolerance 3000.

# Tight tolerance: 800 km/s (DR1-concordance style)
python reference_paul_match/match_dla_cats.py \
    --cnn_catalog data/CNN/dlacat_afterburner.fits \
    --gp_catalog  data/GP/dlacat-matterhorn-main-dark.fits \
    --tmp_catalog data/dlatoolkit/dlacat-matterhorn-uniqpix-balcat-main-dark-v0-20260611-good.fits \
    --out_catalog outputs/golden/combined_matterhorn_800.fits \
    --velocity_tolerance 800.
```

Each run takes ~1 minute and prints its progress. **Expected results:**

| vtol | `Found … unique DLA systems` | output size |
|---|---|---|
| `3000.` | **2,360,685** | ~824 MB |
| `800.` | **2,407,345** | ~840 MB |

(If your row counts differ, the input catalogs changed — see `README.md`
§ Schema consistency.)

> **Verify the refactored package reproduces this byte-for-byte:** once the two
> catalogs above exist under `outputs/golden/`, run
> `python -m pytest tests/test_regression_golden.py`. It re-runs the merge via
> the tested `combined_dla` package and asserts the table data is identical to
> these reference outputs at both tolerances (the science-preservation guard).

## 4. Read the output

```python
from astropy.table import Table
import numpy as np

cat = Table.read("outputs/golden/combined_matterhorn_3000.fits")  # HDU 'DLACAT'
print(len(cat), "unique DLA systems")

# One row = one unique system; each finder's values sit side by side.
# IS_DLA_<F> == 1 marks which finder(s) detected the system.
both_cnn_gp = cat[(cat["IS_DLA_CNN"] == 1) & (cat["IS_DLA_GP"] == 1)]

# The merge applies NO confidence/NHI cuts — apply them yourself, e.g. a
# GP-confident, real-DLA selection (paper-style):
gp_dla = cat[(cat["IS_DLA_GP"] == 1) & (cat["P_DLA_GP"] > 0.99)
             & (cat["DLAFLAG_GP"] == 0) & (cat["NHI_GP"] > 20.3)]
```

## 5. Output columns (matterhorn run, 44 columns)

> A standalone companion doc, **`outputs/golden/README.md`**, is written next to
> the generated catalogs with the full column dictionary (types + meanings), the
> `-1` missing-value convention, the `IS_DLA_*` flags, and usage caveats.
> (`outputs/` is gitignored, so it lives only in your local run, alongside the
> `*.fits` it documents.) The summary below is the quick reference.

**Per-sightline:** `TARGETID`, `TARGET_RA`, `TARGET_DEC`, `Z_QSO`, `S2N` (CNN),
`SNR_FOREST`, `SNR_REDSIDE` (GP/TMP).
**Pass-through (input-version dependent):** `ABSORBER_TYPE`, `AFTERBURNER_APPLIED`,
`NHI_FINDER`, `NHI_AFTERBURNER` (CNN); `COEFF` (TMP); `LOGP_DLA`, `LOGP_NULL`,
`MODEL_P`, `P_NULL`, `BAL_FLAG`, `LYBETA_FLAG`, `LYBETA_PARENT_TID`,
`LYBETA_PARENT_Z`, `NHI_CONSISTENCY_FLAG`, `PDLA_SATURATED_FLAG` (GP); `DLAID`.
**Per finder:**
- CNN: `Z_DLA_CNN`, `NHI_CNN`, `NHI_STD_CNN`, `DLA_CONFIDENCE_CNN`
- GP:  `Z_DLA_GP`, `Z_DLA_ERR_GP`, `NHI_GP`, `NHI_ERR_GP`, `DLAFLAG_GP`, `P_DLA_GP`
- TMP: `Z_DLA_TMP`, `Z_DLA_ERR_TMP`, `NHI_TMP`, `NHI_ERR_TMP`, `DELTACHI2_TMP`

**Flags:** `IS_DLA_CNN`, `IS_DLA_GP`, `IS_DLA_TMP`, `IS_DLA_CNN_GP`,
`IS_DLA_CNN_TMP`, `IS_DLA_GP_TMP`. Missing finder values are filled with `-1`.

## 6. Input column maps (what each finder provides)

| canonical | CNN afterburner | GP matterhorn | DLA-toolkit -good |
|---|---|---|---|
| sightline id | `TARGETID` | `TARGETID` | `TARGETID` |
| coords | `TARGET_RA/DEC` | `RA/DEC` | `RA/DEC` |
| QSO z | `Z_QSO` | `Z_QSO` | `Z_QSO` |
| SNR | `S2N` | `SNR_FOREST`, `SNR_REDSIDE` | `SNR_FOREST`, `SNR_REDSIDE` |
| DLA z | `Z_DLA` | `Z_DLA` (+`Z_DLA_ERR`) | `Z_DLA` (+`Z_DLA_ERR`) |
| NHI | `NHI` | `NHI` | `NHI` |
| NHI err | `NHI_STD` | `NHI_ERR` | `NHI_ERR` |
| confidence | `DLA_CONFIDENCE` | `P_DLA` | `DELTACHI2` |
| quality flag | — | `DLAFLAG` | — (in `-flagged` only) |
| rows | 1,482,245 | 1,175,994 | 230,186 |

> Reminder: `data/` and `reference_paul_match/*.py` are **read-only**. All
> outputs go to `outputs/`.
