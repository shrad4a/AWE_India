from components.common import caveat, page, state
from components import plots

import json

import pandas as pd
import streamlit as st

from awe_atlas.niwe import reader

page("NIWE Data (main dataset)")
state()
d = reader.niwe_dir()
st.markdown(f"""
**Main dataset:** NIWE *India Wind Potential 150 m Map wind atlas Data* (500 m grid, 150 m AGL, long-term climatology).

**How to add it:** download `150m_Map_Data_A_to_G.zip` from niwe.res.in → Open Datasets, then **copy the zip (or the
extracted CSV / Excel file) into this folder:**

`{d}`

…or upload it here (large files are faster to copy into the folder).
""")
up = st.file_uploader("Upload NIWE file", type=["zip", "csv", "xlsx", "xls"])
if up is not None:
    t = d / up.name
    if not t.exists():
        with open(t, "wb") as fh:
            fh.write(up.getbuffer())
        st.success(f"Saved {t}")

files = reader.find_files()
if not files:
    st.info("No NIWE file found yet.")
    st.stop()
f = st.selectbox("NIWE file", files, format_func=lambda p: f"{p.name} ({p.stat().st_size / 1e6:.0f} MB)")
meta_txt = reader.zip_metadata(f)
if meta_txt:
    with st.expander("NIWE metadata file (from the zip)"):
        st.text(meta_txt[:20000])
head = reader.peek(f, 5)
st.markdown("**First rows of the file**")
st.dataframe(head, use_container_width=True)

mapping = reader.detect_columns(head.columns)
st.markdown("**Column mapping** (detected automatically — correct it if needed)")
cols = st.columns(5)
new = {}
for i, (field, (unit, _)) in enumerate(reader.FIELDS.items()):
    opts = ["—"] + list(head.columns)
    cur = mapping.get(field)
    sel = cols[i % 5].selectbox(f"{field} [{unit}]", opts, index=opts.index(cur) if cur in opts else 0, key=f"m_{field}")
    if sel != "—":
        new[field] = sel
missing = [x for x in reader.REQUIRED if x not in new]
if missing:
    st.error(f"Required columns not mapped: {missing}")
if st.button("Save mapping"):
    (d / "column_mapping.json").write_text(json.dumps(new, indent=2))
    st.success("Saved data/raw/niwe/column_mapping.json")

if st.button("Scan whole file (row count, ranges, overview map)", type="primary"):
    with st.spinner("Reading the full file in chunks…"):
        s = reader.summary(f, sample_every=100)
    st.metric("Grid points", f"{s['rows']:,}")
    st.dataframe(pd.DataFrame(s["ranges"]).T.round(3), use_container_width=True)
    smp = s["sample"]
    if len(smp):
        st.plotly_chart(plots.india_map(smp["lat"], smp["lon"], smp["speed"], "m/s", "NIWE mean wind speed at 150 m (1 % sample)", size=3),
                        use_container_width=True)
        st.caption(f"Latitude {smp['lat'].min():.2f}–{smp['lat'].max():.2f}, longitude {smp['lon'].min():.2f}–{smp['lon'].max():.2f}. "
                   "The file name 'A_to_G' may mean only some states are included — check coverage on the map.")
caveat("NIWE is model output (meso-micro downscaling corroborated by NIWE masts), not measurement, and a long-term "
       "average without seasonal or hourly information. Ground elevation is estimated from NIWE's 150 m pressure (ISA).")
