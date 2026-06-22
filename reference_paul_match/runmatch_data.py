python match_dla_cats.py \
    --cnn_catalog /global/cfs/cdirs/desi/users/tingtan/DLA_finder/data/loa/dlacat_afterburner.fits \
    --gp_catalog /global/cfs/cdirs/desicollab/users/jibancat/DLA/loa/dlacat-loa-main-dark-learned-epoch920-20250912.fits \
    --tmp_catalog /global/cfs/cdirs/desi/users/abrodze/DLA/dlatoolkit-catalogs/loa/dlacat-loa-main-dark-v1-20250821-good.fits \
    --out_catalog dla_data_match_lower_tol.fits \
    --velocity_tolerance 800.