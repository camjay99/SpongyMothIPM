"""Merge per-window forecast rasters into one mosaic raster per year.

forecast_models_v1.py writes one file per (window, year) into a directory
named after the CMIP6 scenario, e.g. pheno_future_{window}_{year}.tif. This
script mosaics all window tiles for a given scenario/year into a single
raster, prepending a user-supplied scenario label to the output filename and
recording it as raster metadata.
"""

import argparse
import glob
import os
import re

import rasterio as rio
from rasterio.merge import merge

FILENAME_RE = re.compile(r'^pheno_future_(\d+)_(\d+)\.tif$')

parser = argparse.ArgumentParser(
    description='Mosaic per-window forecast rasters into one raster per year.')
parser.add_argument('--dir', '-d', type=str, required=True,
                    help='Directory containing one scenario\'s pheno_future_{window}_{year}.tif files.')
parser.add_argument('--scenario', '-s', type=str, required=True,
                    help='Scenario label, prepended to output filenames and stored as raster metadata.')
parser.add_argument('--out_dir', '-o', type=str, default=None,
                    help='Directory to write merged rasters to. Defaults to --dir.')
parser.add_argument('--year', '-y', type=int, action='append', default=None,
                    help='Year to merge. May be passed multiple times. Defaults to every year found in --dir.')
args = parser.parse_args()

out_dir = args.out_dir or args.dir
os.makedirs(out_dir, exist_ok=True)

# Group files in --dir by year.
files_by_year = {}
for path in glob.glob(os.path.join(args.dir, 'pheno_future_*_*.tif')):
    match = FILENAME_RE.match(os.path.basename(path))
    if not match:
        continue
    year = int(match.group(2))
    files_by_year.setdefault(year, []).append(path)

if args.year:
    years = args.year
    missing = [y for y in years if y not in files_by_year]
    if missing:
        raise ValueError(f'No files found for requested year(s): {missing}')
else:
    years = sorted(files_by_year)

if not years:
    raise ValueError(f'No pheno_future_*_*.tif files found in {args.dir}')

for year in years:
    paths = sorted(files_by_year[year])
    print(f'Merging {len(paths)} window(s) for year {year}')

    srcs = [rio.open(p) for p in paths]
    try:
        mosaic, out_transform = merge(srcs)

        out_profile = srcs[0].profile.copy()
        out_profile.update({
            'height': mosaic.shape[1],
            'width': mosaic.shape[2],
            'transform': out_transform,
        })

        out_path = os.path.join(out_dir, f'{args.scenario}_pheno_future_{year}.tif')
        with rio.open(out_path, 'w', **out_profile) as dst:
            dst.write(mosaic)
            for band in range(1, out_profile['count'] + 1):
                desc = srcs[0].descriptions[band - 1]
                if desc:
                    dst.set_band_description(band, desc)
            dst.update_tags(scenario=args.scenario, year=str(year))
    finally:
        for src in srcs:
            src.close()

    print(f'Saved merged raster for {year} to {out_path}')
