"""Smoke-run every Streamlit page against STUB UI modules (streamlit, plotly, folium, streamlit_folium).

This exercises page logic — imports, engine calls, session-state flow, data handling — without a browser.
It does not test rendering. Data: SYNTHETIC fixture profiles only. When the real Streamlit is installed,
also run `streamlit run app/Home.py` (see README).
"""
from __future__ import annotations

import io
import runpy
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[2] / "app"
PRESS = {"Compute India map", "Scan whole file (row count, ranges, overview map)", "3 · Build PINN training table",
         "Train + cross-validate", "Run screening", "Process flight"}


class _Stop(Exception):
    pass


class _Ctx:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, k):
        return getattr(self._st, k)


class _State(dict):
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def make_streamlit(uploads: dict):
    st = types.ModuleType("streamlit")
    st.session_state = _State()
    st.calls = []
    noop = lambda *a, **k: st.calls.append(a[:1])  # noqa: E731
    for name in ("set_page_config", "markdown", "title", "header", "subheader", "write", "caption", "info", "warning",
                 "error", "success", "json", "table", "dataframe", "metric", "plotly_chart", "download_button"):
        setattr(st, name, noop)
    st.stop = lambda: (_ for _ in ()).throw(_Stop())
    st.rerun = lambda: (_ for _ in ()).throw(_Stop())
    st.progress = lambda *a, **k: types.SimpleNamespace(progress=lambda *a, **k: None)
    st.spinner = lambda *a, **k: _Ctx(st)
    st.expander = lambda *a, **k: _Ctx(st)
    st.sidebar = _Ctx(st)
    st.columns = lambda spec, **k: [_Ctx(st) for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.tabs = lambda labels: [_Ctx(st) for _ in labels]

    def cache_data(fn=None, **k):
        return fn if fn is not None else (lambda f: f)
    st.cache_data = cache_data
    st.text_input = lambda label, value="", **k: value
    st.text_area = lambda label, value="", **k: value
    st.number_input = lambda label, *a, value=None, **k: value if value is not None else (a[2] if len(a) >= 3 else (a[0] if a else 0))
    st.selectbox = lambda label, options, index=0, **k: list(options)[index] if len(list(options)) else None
    st.multiselect = lambda label, options, default=None, **k: list(default) if default is not None else []
    st.button = lambda label, **k: label in PRESS
    st.checkbox = lambda label, value=False, **k: value
    st.toggle = lambda label, value=False, **k: value
    st.radio = lambda label, options, **k: list(options)[0]
    st.slider = lambda label, *a, **k: k.get("value", a[2] if len(a) >= 3 else a[0])
    st.select_slider = lambda label, options, value=None, **k: value if value is not None else list(options)[0]
    st.date_input = lambda label, value=None, **k: value
    st.file_uploader = lambda label, **k: uploads.get(st.session_state.get("_page"), {}).get(label)
    st.data_editor = lambda df, **k: df
    st.column_config = types.SimpleNamespace(SelectboxColumn=lambda **k: None)
    return st


def install_stubs(uploads):
    st = make_streamlit(uploads)
    go = types.ModuleType("plotly.graph_objects")

    class Fig:
        def __init__(self, *a, **k):
            self.traces = list(a)

        def add_trace(self, t):
            self.traces.append(t)

        def update_layout(self, **k):
            pass

        def add_vline(self, **k):
            pass

        def add_scatter(self, **k):
            self.traces.append(k)

        def update_geos(self, **k):
            pass

    go.Figure = Fig
    for n in ("Scatter", "Scattergl", "Bar", "Barpolar", "Heatmap", "Histogram", "Scattergeo"):
        setattr(go, n, lambda *a, **k: dict(k))
    plotly = types.ModuleType("plotly")
    plotly.graph_objects = go
    stf = types.ModuleType("streamlit_folium")
    stf.st_folium = lambda *a, **k: {}
    return {"streamlit": st, "plotly": plotly, "plotly.graph_objects": go, "folium": mock.MagicMock(), "streamlit_folium": stf}


def s_val_ok(s):
    v = s.get("validation")
    return bool(v) and "SYNTHETIC" in v and v["SYNTHETIC"]["matching"]["n_soundings"] == 2


class Upload(io.BytesIO):
    def __init__(self, name, data):
        super().__init__(data)
        self.name = name

    def getvalue(self):
        return super().getvalue()


def test_all_pages_run(synthetic_igra_network, isolated_dirs, monkeypatch):
    from awe_atlas.niwe import reader
    from tests.conftest import write_synthetic_niwe
    write_synthetic_niwe(reader.niwe_dir() / "150m_Map_Data_SYNTHETIC.csv", n=3000)
    t = pd.date_range("2020-03-01 06:00", periods=120, freq="1s")
    kite = pd.DataFrame({"timestamp": t.astype(str), "lat": 22.25 + np.arange(120) * 1e-6, "lon": 69.0, "gps_alt": 20 + np.arange(120) * 0.5,
                         "pressure": 101325 - np.arange(120) * 6.0, "wind_speed": 6.0, "tension": 150.0})
    uploads = {"06_Experimental_Validation.py": {"Kite flight CSV": Upload("SYNTHETIC_flight.csv", kite.to_csv(index=False).encode())}}
    stubs = install_stubs(uploads)
    for k, v in stubs.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.syspath_prepend(str(APP))
    for mod in [m for m in sys.modules if m.startswith("components")]:
        monkeypatch.delitem(sys.modules, mod)
    st = stubs["streamlit"]
    real_read_csv = pd.read_csv
    monkeypatch.setattr(pd, "read_csv", lambda f, *a, **k: real_read_csv(io.BytesIO(f.getvalue()) if isinstance(f, Upload) else f, *a, **k))
    order = ["Home.py", "02_NIWE_Data.py", "03_IGRA_Data.py", "04_PINN_Model.py", "01_AWE_Site_Map.py",
             "05_AWE_Configuration.py", "06_Experimental_Validation.py", "07_GIS_Constraints.py", "Home.py"]
    ran, stopped = [], []
    for name in order:
        page = APP / name if name == "Home.py" else APP / "pages" / name
        st.session_state["_page"] = name
        try:
            runpy.run_path(str(page), run_name="__main__")
            ran.append(name)
        except _Stop:
            stopped.append(name)
    assert not stopped, stopped
    from awe_atlas.niwe.atlas import load_latest
    from awe_atlas.ml.pinn_profile import PINNProfile
    latest = load_latest()
    assert latest["meta"]["profile_model"].startswith("PINN") and latest["meta"]["rows_processed"] == 3000
    assert PINNProfile.load().meta["cv_summary"]
    assert st.session_state["flight"]["summary"]["max_altitude_agl_m"] > 0
