"""Dummy ERA5-shaped arrays for CODE TESTS ONLY (never used for results)."""
import numpy as np

G0 = 9.80665


def make_year(seed, months=(1, 4), days=(1, 4, 10, 13, 19, 22, 28, 30), hours=(0, 3, 6, 9, 12, 15, 18), ny=23, nx=21):
    rng = np.random.default_rng(seed)
    lat = np.linspace(30, 8, ny)
    lon = np.linspace(68, 88, nx)
    plev = np.array([1000, 975, 950, 925, 900, 875, 850, 825, 800.])
    times = np.array([np.datetime64(f"2024-{m:02d}-{d:02d}T{h:02d}:00") for m in months for d in days for h in hours]).astype("datetime64[ns]")
    nt = len(times)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    zs_m = 300 + 600 * np.sin(LA / 6) * np.cos(LO / 7) ** 2
    zsg = np.broadcast_to(zs_m * G0, (nt, ny, nx)).astype("f4")
    sp = (101325 * (1 - zs_m / 44330.8) ** 5.255)[None].repeat(nt, 0)
    hmsl = 44330.8 * (1 - (plev / 1013.25) ** 0.190263)
    hm = np.broadcast_to(hmsl[None, :, None, None], (nt, len(plev), ny, nx))
    T_ = 288.15 - 0.0065 * hm
    base = 5 + 3 * rng.random((nt, 1, ny, nx)) + 2 * np.sin(LA / 5)[None, None]
    hagl = np.maximum(hm - zs_m[None, None], 1)
    spd = base * (hagl / 100) ** 0.14 * (1 + 0.03 * rng.standard_normal(hm.shape))
    ang = np.deg2rad(40 + 10 * np.log(hagl / 100))
    u, v = spd * np.cos(ang), spd * np.sin(ang)

    def surf(h):
        s = base[:, 0] * (h / 100) ** 0.14
        a = np.deg2rad(40 + 10 * np.log(h / 100))
        return (s * np.cos(a)).astype("f4"), (s * np.sin(a)).astype("f4")
    u100, v100 = surf(100)
    u10, v10 = surf(10)
    return {"time": times, "lat": lat, "lon": lon, "plev_hpa": plev, "z": (hm * G0).astype("f4"), "t": T_.astype("f4"),
            "u": u.astype("f4"), "v": v.astype("f4"), "u10": u10, "v10": v10, "u100": u100, "v100": v100, "sp": sp.astype("f4"),
            "blh": (600 + 300 * rng.random((nt, ny, nx))).astype("f4"), "t2m": (300 - 0.0065 * zs_m[None].repeat(nt, 0)).astype("f4"),
            "fsr": np.full((nt, ny, nx), 0.1, "f4"), "zs": zsg}
