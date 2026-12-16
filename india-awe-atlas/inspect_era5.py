import xarray as xr, glob
for f in sorted(glob.glob(r"data\raw\era5\**\*.nc", recursive=True)):
    ds = xr.open_dataset(f)
    print("\n=====", f)
    print(ds)
    for v in ds.data_vars:
        print(v, dict(ds[v].sizes), ds[v].attrs.get("units"), ds[v].attrs.get("long_name"))