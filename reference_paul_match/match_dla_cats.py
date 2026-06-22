"""
Script to hierarchically merge three DLA catalogs (CNN, GP, and Template).

This script implements a fast, vectorized version of the logic in the original
`combine_catalogs` function. It identifies unique DLA systems by finding the
single best redshift match across the catalogs, avoiding the duplication of DLAs.

The matching hierarchy is:
1.  Start with CNN DLAs and find their best match in GP and Template catalogs.
2.  Take the remaining unmatched GP DLAs and find their best match in the
    remaining Template catalog.
3.  Include all remaining unmatched Template DLAs.

"""

import sys
import numpy as np
from astropy.io import fits
from astropy.table import Table, join, vstack, unique
import time
import argparse
from datetime import datetime
import getpass
from tqdm import tqdm

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Merge CNN, GP, and Template DLA catalogs.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--cnn_catalog', required=True,
                        help='Path to the CNN DLA catalog FITS file.')
    parser.add_argument('--gp_catalog', required=True,
                       help='Path to the GP DLA catalog FITS file.')
    parser.add_argument('--tmp_catalog', required=True,
                       help='Path to the Template DLA catalog FITS file.')
    parser.add_argument('--out_catalog', required=True,
                        help='Path for the output merged FITS file.')
    parser.add_argument(
        '--velocity_tolerance',
        type=float,
        default=3000.0,      # used if the flag is NOT provided
        help='Velocity matching tolerance in km/s (default: 3000)'
    )
    
    return parser.parse_args()


def load_catalog(filepath, hdu_index=1):
    """Load a catalog from a FITS file into an Astropy Table."""
    try:
        with fits.open(filepath) as hdul:
            table = Table(hdul[hdu_index].data)
        return table
    except Exception as e:
        print(f"Error loading {filepath}: {e}", file=sys.stderr)
        return None


def calc_redshift_tolerance(z, vtol=3000.):
    """
    Calculates the redshift tolerance dz corresponding to a velocity
    tolerance of 3000 km/s.
    """
    return vtol * (1. + z) / 2.99792458e5


def find_best_matches(primary_cat, secondary_cat, suffix1, suffix2, vtol):
    """
    For each DLA in primary_cat, find the single best-matching DLA in 
    secondary_cat, ensuring one-to-one matches. A 'best' match is the one 
    with the smallest redshift difference, using NHI difference as a tie-breaker.
    """
    if len(primary_cat) == 0 or len(secondary_cat) == 0:
        return Table()

    pairs = join(primary_cat, secondary_cat, keys='TARGETID', join_type='inner')
    if len(pairs) == 0: return Table()
    
    # Calculate redshift difference and tolerance for all pairs
    delta_z = np.abs(pairs[f'Z_DLA_{suffix1}'] - pairs[f'Z_DLA_{suffix2}'])
    ztol = calc_redshift_tolerance(pairs[f'Z_DLA_{suffix1}'], vtol=vtol)

    # Calculate NHI difference for tie-breaking
    nhi1 = np.where(pairs[f'NHI_{suffix1}'] > 0, pairs[f'NHI_{suffix1}'], np.inf)
    nhi2 = np.where(pairs[f'NHI_{suffix2}'] > 0, pairs[f'NHI_{suffix2}'], np.inf)
    delta_nhi = np.abs(nhi1 - nhi2)
    
    pairs['delta_z'] = delta_z
    pairs['delta_nhi'] = delta_nhi
    
    candidates = pairs[delta_z < ztol]
    if len(candidates) == 0: return Table()

    # Sort by best match quality (closest z, then closest NHI)
    candidates.sort(['delta_z', 'delta_nhi'])
    
    # Greedy selection of best pairs: ensure each DLA is used only once.
    best_primary_matches = unique(candidates, keys=f'dla_id_{suffix1.lower()}', keep='first')
    best_unique_matches = unique(best_primary_matches, keys=f'dla_id_{suffix2.lower()}', keep='first')
    
    # Define columns to keep from the secondary catalog
    cols_to_keep = [f'dla_id_{suffix1.lower()}', f'dla_id_{suffix2.lower()}', f'Z_DLA_{suffix2}', f'NHI_{suffix2}']
    for err_col in [f'Z_DLA_ERR_{suffix2}', f'NHI_ERR_{suffix2}', f'NHI_STD_{suffix2}']:
        if err_col in best_unique_matches.colnames:
            cols_to_keep.append(err_col)

    # Also keep any other secondary-catalog columns that are suffixed with _{suffix2}
    # (this will include P_DLA_GP, DELTACHI2_TMP, DLA_CONFIDENCE_CNN if they exist)
    for c in best_unique_matches.colnames:
        if c.endswith(f'_{suffix2}') and c not in cols_to_keep:
            cols_to_keep.append(c)

    # Finally, return only those columns
    return best_unique_matches[cols_to_keep]


def get_ordered_finder_cols(table, suffix):
    """Helper function to get ordered columns for a specific finder."""
    ordered_cols = []
    all_finder_cols = [c for c in table.colnames if f'_{suffix}' in c and 'IS_DLA' not in c]

    # Handle Z_DLA and its error
    if f'Z_DLA_{suffix}' in all_finder_cols:
        ordered_cols.append(f'Z_DLA_{suffix}')
    if f'Z_DLA_ERR_{suffix}' in all_finder_cols:
        ordered_cols.append(f'Z_DLA_ERR_{suffix}')

    # Handle NHI and its error/std
    if f'NHI_{suffix}' in all_finder_cols:
        ordered_cols.append(f'NHI_{suffix}')
    if f'NHI_ERR_{suffix}' in all_finder_cols:
        ordered_cols.append(f'NHI_ERR_{suffix}')
    if f'NHI_STD_{suffix}' in all_finder_cols:  # Specific to CNN
        ordered_cols.append(f'NHI_STD_{suffix}')

    # Add any remaining columns for this finder, sorted alphabetically
    remaining_cols = sorted([c for c in all_finder_cols if c not in ordered_cols])
    ordered_cols.extend(remaining_cols)

    return ordered_cols


def main():
    """Main execution script."""
    total_start_time = time.time()
    args = parse_arguments()

    # --- Step 1: Load and Prepare Catalogs ---
    print("=" * 60)
    print("Step 1: Loading and preparing catalogs")
    
    cnn_catalog = load_catalog(args.cnn_catalog)
    gp_catalog = load_catalog(args.gp_catalog)
    tmp_catalog = load_catalog(args.tmp_catalog)

    vel_tol = args.velocity_tolerance
    
    if any(cat is None for cat in [cnn_catalog, gp_catalog, tmp_catalog]):
        sys.exit("One or more catalogs failed to load. Aborting.")
        
    for cat, suffix in tqdm([
        (cnn_catalog, 'CNN'), (gp_catalog, 'GP'), (tmp_catalog, 'TMP')
    ], desc="Preparing catalogs"):
        cat[f'dla_id_{suffix.lower()}'] = np.arange(len(cat))
        
        # Rename common columns, using try/except for robustness
        try: cat.rename_column('Z_DLA', f'Z_DLA_{suffix}')
        except KeyError: pass
        try: cat.rename_column('Z_DLA_ERR', f'Z_DLA_ERR_{suffix}')
        except KeyError: pass
        try: cat.rename_column('NHI', f'NHI_{suffix}')
        except KeyError: pass
        
        # Handle NHI error column which has different names
        try:
            if 'NHI_STD' in cat.colnames and suffix == 'CNN':
                cat.rename_column('NHI_STD', f'NHI_STD_{suffix}')
            elif 'NHI_ERR' in cat.colnames:
                cat.rename_column('NHI_ERR', f'NHI_ERR_{suffix}')
        except KeyError: pass

        # Keep per-finder diagnostic columns too (rename them to a canonical suffixed name).
        # CNN has DLA_CONFIDENCE, GP has P_DLA, TMP has DELTACHI2 (but this is robust to presence/absence).
        # GP also has DLAFLAG still so save as well
        for extra in ['P_DLA', 'DELTACHI2', 'DLA_CONFIDENCE', 'DLAFLAG']:
            try:
                # rename only if this catalog has the base column
                cat.rename_column(extra, f'{extra}_{suffix}')
            except KeyError:
                pass
        
    print(f"\nCNN Catalog rows: {len(cnn_catalog)}")
    print(f"GP Catalog rows: {len(gp_catalog)}")
    print(f"Template Catalog rows: {len(tmp_catalog)}\n")

    # --- Step 2: Hierarchical Matching ---
    print("=" * 60)
    print("Step 2: Performing hierarchical DLA matching")
    match_start_time = time.time()
    
    print(" -> Matching CNN DLAs to GP and TMP...")
    cnn_gp_best = find_best_matches(cnn_catalog, gp_catalog, 'CNN', 'GP', vel_tol)
    cnn_tmp_best = find_best_matches(cnn_catalog, tmp_catalog, 'CNN', 'TMP', vel_tol)

    dla_systems_cnn = cnn_catalog.copy()
    if len(cnn_gp_best) > 0:
        dla_systems_cnn = join(dla_systems_cnn, cnn_gp_best, keys='dla_id_cnn', join_type='left')
    if len(cnn_tmp_best) > 0:
        dla_systems_cnn = join(dla_systems_cnn, cnn_tmp_best, keys='dla_id_cnn', join_type='left')

    print(" -> Matching remaining GP DLAs to remaining TMP...")
    used_gp_ids = set(dla_systems_cnn['dla_id_gp'][~dla_systems_cnn['dla_id_gp'].mask]) if 'dla_id_gp' in dla_systems_cnn.colnames else set()
    used_tmp_ids = set(dla_systems_cnn['dla_id_tmp'][~dla_systems_cnn['dla_id_tmp'].mask]) if 'dla_id_tmp' in dla_systems_cnn.colnames else set()
    
    gp_remaining = gp_catalog[~np.isin(gp_catalog['dla_id_gp'], list(used_gp_ids))]
    tmp_remaining_for_gp = tmp_catalog[~np.isin(tmp_catalog['dla_id_tmp'], list(used_tmp_ids))]

    gp_tmp_best = find_best_matches(gp_remaining, tmp_remaining_for_gp, 'GP', 'TMP', vel_tol)

    dla_systems_gp = gp_remaining.copy()
    if len(gp_tmp_best) > 0:
        dla_systems_gp = join(dla_systems_gp, gp_tmp_best, keys='dla_id_gp', join_type='left')

    print(" -> Collecting remaining TMP DLAs...")
    if 'dla_id_tmp' in dla_systems_gp.colnames:
        newly_used_tmp_ids = set(dla_systems_gp['dla_id_tmp'][~dla_systems_gp['dla_id_tmp'].mask])
        used_tmp_ids.update(newly_used_tmp_ids)

    tmp_remaining = tmp_catalog[~np.isin(tmp_catalog['dla_id_tmp'], list(used_tmp_ids))]
    dla_systems_tmp = tmp_remaining.copy()

    print(" -> Assembling final DLA system table...")
    final_table = vstack([dla_systems_cnn, dla_systems_gp, dla_systems_tmp], join_type='outer')

    print(f"DLA matching completed in {time.time() - match_start_time:.2f} seconds.")
    print(f"Found {len(final_table)} unique DLA systems.\n")
    
    # --- Step 3: Final Cleanup, Flag Creation, and Reordering ---
    print("=" * 60)
    print("Step 3: Finalizing table")
    
    # Create final flag and fill masked value columns
    for suffix in ['CNN', 'GP', 'TMP']:
        final_table[f'IS_DLA_{suffix}'] = (~final_table[f'Z_DLA_{suffix}'].mask).astype(np.int16)
        for col in final_table.colnames:
             if (f'Z_DLA_{suffix}' in col or f'NHI_{suffix}' in col) and col in final_table.colnames:
                final_table[col].fill_value = -1.0
                final_table[col] = final_table[col].filled()

    # Cross match flags
    final_table['IS_DLA_CNN_GP'] = ((final_table['IS_DLA_CNN'] == 1) & (final_table['IS_DLA_GP'] == 1)).astype(np.int16)
    final_table['IS_DLA_CNN_TMP'] = ((final_table['IS_DLA_CNN'] == 1) & (final_table['IS_DLA_TMP'] == 1)).astype(np.int16)
    final_table['IS_DLA_GP_TMP'] = ((final_table['IS_DLA_GP'] == 1) & (final_table['IS_DLA_TMP'] == 1)).astype(np.int16)
    
    # Remove temporary ID columns
    for col in final_table.colnames:
        if 'dla_id' in col or 'delta_' in col:
            final_table.remove_column(col)

        # Coalesce RA and DEC columns before reordering
    print(" -> Coalescing RA/DEC columns...")
    if 'TARGET_RA' in final_table.colnames and 'RA' in final_table.colnames:
        fill_mask = final_table['TARGET_RA'].mask & ~final_table['RA'].mask
        final_table['TARGET_RA'][fill_mask] = final_table['RA'][fill_mask]
    if 'TARGET_DEC' in final_table.colnames and 'DEC' in final_table.colnames:
        fill_mask = final_table['TARGET_DEC'].mask & ~final_table['DEC'].mask
        final_table['TARGET_DEC'][fill_mask] = final_table['DEC'][fill_mask]

    # Remove the original RA/DEC source columns
    cols_to_remove = [col for col in ['RA', 'DEC'] if col in final_table.colnames]
    if cols_to_remove:
        final_table.remove_columns(cols_to_remove)

    # Reorder columns for final output
    print(" -> Reordering columns for final output table...")

    # Define the desired column order
    prefix_cols = ['TARGETID', 'TARGET_RA', 'TARGET_DEC', 'Z_QSO', 'S2N', 'SNR_FOREST', 'SNR_REDSIDE']

    # Use helper function to get ordered finder columns
    cnn_cols = get_ordered_finder_cols(final_table, 'CNN')
    gp_cols = get_ordered_finder_cols(final_table, 'GP')
    tmp_cols = get_ordered_finder_cols(final_table, 'TMP')

    flag_cols = sorted([c for c in final_table.colnames if 'IS_DLA' in c])

    # Check for existence of prefix columns and get any others
    existing_prefix_cols = [c for c in prefix_cols if c in final_table.colnames]
    categorized_cols = set(existing_prefix_cols + cnn_cols + gp_cols + tmp_cols + flag_cols)
    other_cols = sorted([c for c in final_table.colnames if c not in categorized_cols])

    # Assemble the final ordered list
    final_col_order = existing_prefix_cols + other_cols + cnn_cols + gp_cols + tmp_cols + flag_cols

    # Apply the new order
    final_table = final_table[final_col_order]
    
    # --- Step 4: Write output to FITS file ---
    print("=" * 60)
    print("Step 4: Writing output")
    
    primary_hdu = fits.PrimaryHDU()
    result_hdu = fits.BinTableHDU(final_table, name='DLACAT')
    
    username, creation_date = getpass.getuser(), datetime.utcnow().isoformat()
    result_hdu.header['AUTHOR'] = (username, 'Username of the creator')
    result_hdu.header['CREATED'] = (creation_date, 'Creation date')
    result_hdu.header['COMMAND'] = (' '.join(sys.argv), 'Command used to generate file')
    
    hdulist = fits.HDUList([primary_hdu, result_hdu])
    
    print(f"Writing output to {args.out_catalog}")
    hdulist.writeto(args.out_catalog, overwrite=True)
    
    total_time = time.time() - total_start_time
    print(f"\nTotal execution time: {total_time:.2f} seconds.")
    print("Done.")

if __name__ == '__main__':
    main()

