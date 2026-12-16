from components.common import caveat, page, state

import pandas as pd
import streamlit as st

from awe_atlas.awe.awebox_integration import status as awebox_status
from awe_atlas.awe.configurations import REQUIRED_FOR_CYCLE_MODEL, AWEConfiguration, load_configurations, save_user_configuration

page("AWE Configuration")
s = state()
configs = load_configurations()
cid = st.selectbox("Configuration", list(configs), index=list(configs).index(s["awe_config_id"]) if s["awe_config_id"] in configs else 0,
                   format_func=lambda k: f"{configs[k].name} [{configs[k].origin}]")
s["awe_config_id"] = cid
c = configs[cid]
st.markdown(f"**Architecture:** {c.architecture} · **Wing:** {c.wing_type}")
st.markdown(f"**Reference:** {c.reference}")
if c.notes:
    caveat(c.notes)
miss = c.missing_required()
if miss:
    st.error(f"Unknown required parameters (energy model will not run): {miss}")
if c.uses_assumptions:
    st.warning("This configuration contains analyst-assumed values. Results are software demonstrations, not system assessments.")
st.caption(f"Evidence summary: {c.evidence_summary()}")

rows = [{"parameter": k, "value": r.get("value"), "unit": r.get("unit"), "evidence": r.get("evidence"), "source": r.get("source"),
         "uncertainty": str(r.get("uncertainty") or "")} for k, r in c.parameters.items()]
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

st.subheader("Create a custom configuration")
base = st.selectbox("Start from", list(configs), key="base")
new_id = st.text_input("New configuration id (letters, digits, dashes)", "my-config-1")
new_name = st.text_input("Name", "User configuration")
ref = st.text_area("Reference / provenance for this configuration", "")
tmpl = pd.DataFrame([{"parameter": k, "value": r.get("value"), "unit": r.get("unit"), "source": r.get("source"),
                      "evidence": r.get("evidence") or "user", "unc_low": (r.get("uncertainty") or {}).get("low"),
                      "unc_high": (r.get("uncertainty") or {}).get("high")} for k, r in configs[base].parameters.items()])
ed = st.data_editor(tmpl, hide_index=True, use_container_width=True, num_rows="fixed",
                    column_config={"evidence": st.column_config.SelectboxColumn(options=["published", "derived", "assumption", "user"])})
if st.button("Save configuration"):
    params = {}
    for _, r in ed.iterrows():
        val = None if pd.isna(r["value"]) else float(r["value"])
        unc = None
        if pd.notna(r["unc_low"]) and pd.notna(r["unc_high"]):
            unc = {"type": "uniform", "low": float(r["unc_low"]), "high": float(r["unc_high"])}
        params[r["parameter"]] = {"value": val, "unit": r["unit"], "source": r["source"] or ("" if val is None else "user entry"),
                                  "uncertainty": unc, "evidence": r["evidence"] if val is not None else None}
    try:
        path = save_user_configuration(AWEConfiguration(id=new_id, name=new_name, architecture=configs[base].architecture,
                                                        parameters=params, reference=ref, origin="user"))
        st.success(f"Saved to {path}")
    except ValueError as e:
        st.error(str(e))

st.subheader("Compare configurations")
cmp = st.multiselect("Configurations", list(configs), default=list(configs)[:2])
if cmp:
    st.dataframe(pd.DataFrame({k: configs[k].values() for k in cmp}).loc[REQUIRED_FOR_CYCLE_MODEL], use_container_width=True)

st.subheader("AWEbox")
st.json(awebox_status())
