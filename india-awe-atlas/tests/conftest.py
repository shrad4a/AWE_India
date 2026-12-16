"""Test fixtures. ALL data generated here are SYNTHETIC, created only to test code paths, formats and
equations. They are written to a temporary directory and never enter data/raw or data/processed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("AWE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AWE_OUTPUT_DIR", str(tmp_path / "outputs"))
    (tmp_path / "data" / "raw").mkdir(parents=True)
    yield tmp_path


def igra_station_line(sid, lat, lon, elev, state, name, fy, ly, nobs):
    return f"{sid:11s} {lat:8.4f} {lon:9.4f} {elev:6.1f} {state:2s} {name:30s} {fy:4d} {ly:4d} {nobs:6d}"


def igra_header(sid, y, m, d, h, rel, numlev, lat, lon):
    return f"#{sid:11s} {y:4d} {m:02d} {d:02d} {h:02d} {rel:4s} {numlev:4d} {'ncdc6310':8s} {'':8s} {lat:7d} {lon:8d}"


def igra_level(t1, t2, etime, press, pf, gph, zf, temp, tf, rh, dpdp, wdir, wspd):
    return f"{t1}{t2} {etime:5d} {press:6d}{pf or ' '}{gph:5d}{zf or ' '}{temp:5d}{tf or ' '}{rh:5d} {dpdp:5d} {wdir:5d} {wspd:5d}"


@pytest.fixture
def synthetic_igra_text():
    """Two SYNTHETIC soundings in IGRA2 fixed-width format (values invented for parser tests)."""
    sid = "INM00099999"
    lines = [igra_header(sid, 2020, 1, 1, 0, "2315", 4, 230000, 720000),
             igra_level(2, 1, -9999, 101000, "A", 50, "A", 250, "A", 600, 30, 270, 30),
             igra_level(1, 0, -9999, 100000, "B", 140, "B", 245, "B", 580, 35, 280, 50),
             igra_level(1, 0, -9999, 92500, "B", 800, "B", 200, "B", 500, 50, 300, 100),
             igra_level(1, 0, -9999, 85000, "B", 1500, "B", 150, "B", -9999, -9999, -9999, -9999),
             igra_header(sid, 2020, 1, 1, 12, "1199", 2, 230000, 720000),
             igra_level(2, 1, -9999, 101100, "", 50, "", 280, "", 400, 40, 90, 20),
             igra_level(1, 0, -9999, 100000, "", 145, "", 270, "", 380, 45, 100, -8888)]
    return "\n".join(lines) + "\n"


@pytest.fixture
def synthetic_station_list():
    rows = [igra_station_line("INM00042182", 28.5833, 77.2000, 216.0, "", "SYNTHETIC-A", 1950, 2024, 50000),
            igra_station_line("INM00043003", 19.1167, 72.8500, 14.0, "", "SYNTHETIC-B", 1960, 2024, 40000),
            igra_station_line("USM00072201", 24.5500, -81.7500, 1.0, "FL", "SYNTHETIC-C", 1950, 2024, 60000)]
    return "\n".join(rows) + "\n"


@pytest.fixture
def synthetic_hourly_profiles():
    """SYNTHETIC harmonised profile table: 2 years hourly, power-law-like speed with diurnal cycle."""
    rng = np.random.default_rng(1)
    t = pd.date_range("2019-01-01", "2020-12-31 23:00", freq="h")
    z = np.array([10.0, 60.0, 150.0, 300.0, 600.0, 1000.0, 1500.0])
    base = 6 + 2 * np.sin(2 * np.pi * t.day_of_year.to_numpy() / 365.25) + rng.normal(0, 1.5, len(t))
    spd = np.clip(base[:, None] * (z / 100.0) ** 0.14, 0, None)
    d = np.radians(250 + 0.01 * z)[None, :] * np.ones_like(spd)
    u, v = -spd * np.sin(d), -spd * np.cos(d)
    from awe_atlas.atmospheric.wind_profiles import build_harmonised_table
    p = 101325 * np.exp(-z / 8000.0)
    df = build_harmonised_table(t, 22.0, 70.0, "SYNTHETIC", np.arange(len(z))[::-1], "synthetic", np.broadcast_to(z, spd.shape),
                                u, v, p=np.broadcast_to(p, spd.shape), t=np.full(spd.shape, 300.0), q=np.full(spd.shape, 0.01),
                                processing="SYNTHETIC test fixture")
    return df


# ---------------------------------------------------------------- v0.2: NIWE + IGRA training fixtures (SYNTHETIC)
def write_synthetic_niwe(path, n=3000, seed=0):
    """SYNTHETIC file with NIWE-like headers (header names are guesses of the real format)."""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(8, 30, n)
    lon = rng.uniform(70, 88, n)
    ws = np.clip(4 + 0.15 * (30 - lat) + rng.normal(0, 1, n), 2, 12)
    k = rng.uniform(1.6, 2.6, n)
    A = ws / 0.887
    df = pd.DataFrame({"Latitude": lat, "Longitude": lon, "Mean Wind Speed (m/s)": ws, "Weibull Shape Factor - k": k,
                       "Weibull Scale Factor - A (m/s)": A, "Mean Wind Power Density (W/m2)": 0.5 * 1.15 * ws ** 3 * 1.9,
                       "Mean Temperature (C)": 27.0, "Mean Atmospheric Pressure (kPa)": rng.uniform(92, 100, n),
                       "Mean Air Density (kg/m3)": rng.uniform(1.08, 1.16, n), "Wind Direction": 250.0})
    df.to_csv(path, index=False)
    return path


def write_synthetic_igra_station(raw_igra_dir, sid, elev, alpha, n_soundings=130, seed=0):
    rng = np.random.default_rng(seed)
    lines = []
    t0 = pd.Timestamp("2021-01-01")
    for i in range(n_soundings):
        t = t0 + pd.Timedelta(hours=12 * i)
        hts = [0, 100, 150, 250, 400, 700, 1000]
        lines.append(igra_header(sid, t.year, t.month, t.day, t.hour, "9999", len(hts), 230000, 720000))
        base = rng.uniform(4, 10)
        for j, h in enumerate(hts):
            spd = base * (max(h, 10) / 150.0) ** alpha
            lines.append(igra_level(2 if j == 0 else 3, 1 if j == 0 else 0, -9999, 100000 - 12 * h, "", int(elev + h), "",
                                    250, "", 600, 30, 270, int(round(spd * 10))))
    import zipfile
    raw_igra_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(raw_igra_dir / f"{sid}-data-beg2021.txt.zip", "w") as zf:
        zf.writestr(f"{sid}-data-beg2021.txt", "\n".join(lines) + "\n")


@pytest.fixture
def synthetic_igra_network(isolated_dirs):
    """SYNTHETIC: 6 'Indian' stations with known shear exponents, list + data files in data/raw/igra."""
    raw = isolated_dirs / "data" / "raw" / "igra"
    raw.mkdir(parents=True, exist_ok=True)
    specs = [("INM00090001", 10.0, 76.0, 20.0, 0.12), ("INM00090002", 13.0, 80.0, 10.0, 0.14),
             ("INM00090003", 19.0, 73.0, 50.0, 0.16), ("INM00090004", 23.0, 72.0, 60.0, 0.20),
             ("INM00090005", 26.0, 75.0, 380.0, 0.22), ("INM00090006", 28.5, 77.0, 210.0, 0.25)]
    lines = [igra_station_line(s, la, lo, el, "", f"SYNTH-{i}", 2015, 2025, 5000) for i, (s, la, lo, el, _) in enumerate(specs)]
    (raw / "igra2-station-list.txt").write_text("\n".join(lines) + "\n")
    for i, (s, la, lo, el, a) in enumerate(specs):
        write_synthetic_igra_station(raw, s, el, a, seed=i)
    return specs
