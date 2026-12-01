"""Extend an IGM input file (oggm_shop, UTM 32N) to the north with swissALTI3D (swisstopo).

usage: python extend_domain_swissalti3d.py <input.nc> <output.nc> <tile_dir> <extension_m>
New rows: usurf = usurfobs = swissALTI3D (averaged on the grid), no ice, no observations.
Used to make session4/mont-mine/data/mont-mine-extended.nc (Mont Mine, +2000 m, from the oggm_shop
file input_RGI2000-v7.0-G-11-00907.nc). Data: swissALTI3D (c) swisstopo, open data.
"""
import sys, os, json, urllib.request
import numpy as np, xarray as xr, rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from pyproj import Transformer

fin, fout, tiles, ext = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
os.makedirs(tiles, exist_ok=True)
ds = xr.open_dataset(fin)
x, y = ds.x.values, ds.y.values
dx = float(x[1] - x[0])
flip = y[0] > y[-1]
assert not flip, "expects increasing y"
n_new = int(round(ext / dx))
y_new = y[-1] + dx * np.arange(1, n_new + 1)
n_ov = 10                                       # overlap rows used to check the seam
ys = np.concatenate([y[-n_ov:], y_new])         # rows to compute from swissALTI3D

# bbox of the strip (cell edges), in WGS84 for the STAC query
h = dx / 2
to_wgs = Transformer.from_crs(32632, 4326, always_xy=True)
xs_c = [x[0] - h, x[-1] + h, x[0] - h, x[-1] + h]
ys_c = [ys[0] - h, ys[0] - h, ys[-1] + h, ys[-1] + h]
lon, lat = to_wgs.transform(xs_c, ys_c)
bbox = f"{min(lon)-0.002},{min(lat)-0.002},{max(lon)+0.002},{max(lat)+0.002}"
url = f"https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items?bbox={bbox}&limit=100"
items = json.load(urllib.request.urlopen(url))["features"]
latest = {}                                      # keep the most recent year of each tile
for it in items:
    _, year, tile = it["id"].split("_")
    if tile not in latest or year > latest[tile][0]:
        latest[tile] = (year, it)
paths = []
for tile, (year, it) in sorted(latest.items()):
    href = [a["href"] for k, a in it["assets"].items() if k.endswith("_2_2056_5728.tif")][0]
    p = os.path.join(tiles, os.path.basename(href))
    if not os.path.exists(p):
        urllib.request.urlretrieve(href, p)
    paths.append(p)
print(f"{len(paths)} swissALTI3D tiles (2 m), years {sorted({v[0] for v in latest.values()})}")

srcs = [rasterio.open(p) for p in paths]
mosaic, mtrans = merge(srcs, nodata=-9999)
crs = srcs[0].crs
dst = np.full((len(ys), len(x)), np.nan, dtype="float32")
dtrans = from_origin(x[0] - h, ys[-1] + h, dx, dx)   # north-up grid
reproject(mosaic[0], dst, src_transform=mtrans, src_crs=crs, src_nodata=-9999,
          dst_transform=dtrans, dst_crs="EPSG:32632", dst_nodata=np.nan, resampling=Resampling.average)
dem = dst[::-1]                                  # back to increasing y
print("NaN cells in the new strip:", int(np.isnan(dem[n_ov:]).sum()))

# seam check on ice-free overlap cells
us_old = ds["usurf"].values[-n_ov:]
free = ds["thk"].values[-n_ov:] < 1
d = (dem[:n_ov] - us_old)[free]
print(f"overlap ({n_ov} rows, ice-free): swissALTI3D - oggm usurf: mean {np.nanmean(d):+.1f} m, "
      f"std {np.nanstd(d):.1f} m, max |d| {np.nanmax(np.abs(d)):.1f} m")

new = {}
for v in ds.data_vars:
    a = ds[v].values
    if v in ("usurf", "usurfobs"):
        fill = dem[n_ov:]
    elif v in ("thk", "icemask", "thkinit", "icemaskobs", "dhdt"):
        fill = np.zeros((n_new, len(x)))
    else:                                        # velocity / thickness observations
        fill = np.full((n_new, len(x)), np.nan)
    new[v] = (("y", "x"), np.concatenate([a, fill.astype(a.dtype)], axis=0), ds[v].attrs)
out = xr.Dataset(new, coords={"x": ("x", x, ds.x.attrs), "y": ("y", np.concatenate([y, y_new]), ds.y.attrs)},
                 attrs=ds.attrs)
out.attrs["history_extension"] = f"extended {ext:.0f} m to the north with swissALTI3D (swisstopo), 2 m tiles averaged to {dx:.0f} m"
out.to_netcdf(fout)
print("written", fout, dict(out.sizes), "y max", float(out.y.max()))
