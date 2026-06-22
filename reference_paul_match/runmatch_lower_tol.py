python match_dla_cats.py \
    --cnn_catalog /global/cfs/cdirs/desi/users/tingtan/DLA_finder/mocks/y3_london/dlacat_afterburner.fits \
    --gp_catalog /global/cfs/cdirs/desicollab/users/jibancat/DLA/london_mock/dlacat-v5.9.5-mockcat-learned-epoch920-20250912.fits \
    --tmp_catalog /global/cfs/cdirs/desi/users/abrodze/DLA/dlatoolkit-catalogs/v20250709_mock/dlacat-Y3-jura-london-mock0-20250710-updated-good.fits \
    --out_catalog dla_mock_match_lower_tol.fits \
    --velocity_tolerance 800.