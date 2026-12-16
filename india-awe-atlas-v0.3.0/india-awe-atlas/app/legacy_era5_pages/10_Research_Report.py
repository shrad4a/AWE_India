from components.common import page, state

import json

import pandas as pd
import streamlit as st

from awe_atlas.awe.configurations import load_configurations
from awe_atlas.pipeline import to_jsonable
from awe_atlas.reporting.site_report import build_report, export
from awe_atlas.utils.provenance import list_experiments, read_manifest

page("Research Report")
s = state()
c = load_configurations().get(s["awe_config_id"])
energy = None
if s.get("energy") and "energy" in s["energy"]:
    e = s["energy"]["energy"]
    energy = {"experiment_id": s["energy"]["experiment_id"], **{k: v for k, v in e.items()}}
mc = {str(h): {k: r[k] for k in ("summary", "convention", "fixed_parameters", "distributions", "wind_speed_scale")} for h, r in (s.get("mc") or {}).items()}
man = read_manifest()
used = [m for m in man if any(str(m.get("local_path", "")) in f or f in str(m.get("local_path", "")) for f in s["profile_files"])] or man[-20:]
rep = build_report(site=s["site"], analysis={**(s.get("analysis") or {}), "energy": energy},
                   awe_cfg=c.to_dict() if c else None, validation=s.get("validation"), uncertainty=mc or None,
                   screening=s.get("screening"), feasibility=s.get("feasibility"), sources=used)
rep["processing_metadata"] = {"experiments": list_experiments(10), "profile_files": s["profile_files"]}
st.json(json.loads(json.dumps(to_jsonable(rep), default=str))["feasibility"])
name = st.text_input("Report name", f"site_{s['site']['lat']:.3f}_{s['site']['lon']:.3f}")
if st.button("Generate report files", type="primary"):
    out = export(rep, name)
    for kind, p in out.items():
        st.download_button(f"Download {kind.upper()}", p.read_bytes(), file_name=p.name)
    if s.get("analysis"):
        st.download_button("Download profile summary CSV", s["analysis"]["summary"].to_csv().encode(), "profile_summary.csv")
    if energy and isinstance(energy.get("altitude_table"), pd.DataFrame):
        st.download_button("Download altitude-energy CSV", energy["altitude_table"].to_csv(index=False).encode(), "altitude_energy.csv")
with st.expander("Full report preview (JSON)"):
    st.json(json.loads(json.dumps(to_jsonable(rep), default=str)))
