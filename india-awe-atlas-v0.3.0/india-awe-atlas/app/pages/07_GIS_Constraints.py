from components.common import caveat, page, state
from components.maps import india_map

import json
from pathlib import Path

import streamlit as st
from streamlit_folium import st_folium

from awe_atlas.gis import airspace, grid_infrastructure, protected_areas, site_screening
from awe_atlas.gis.vector import read_features
from awe_atlas.utils.configuration import data_dir

page("GIS and Constraints")
s = state()
la, lo = s["site"]["lat"], s["site"]["lon"]
gis = data_dir() / "gis"
SUB = {"terrain": "dem", "landcover": "worldcover", "protected_areas": "wdpa", "airspace": "airspace", "grid": "grid", "admin": "admin"}

st.markdown("Import authoritative layers (GeoTIFF / GeoJSON / GeoPackage / Shapefile-zip). Each layer can be enabled independently; "
            "missing layers are reported as **not assessed**.")
offshore = st.toggle("Offshore assessment (separate assumptions)", value=False)
cols = st.columns(3)
enabled = {}
for i, (layer, sub) in enumerate(SUB.items()):
    with cols[i % 3]:
        enabled[layer] = st.checkbox(f"Use {layer}", value=True, key=f"en_{layer}")
        up = st.file_uploader(f"{layer} file", key=f"up_{layer}", type=["tif", "tiff", "geojson", "json", "gpkg", "zip", "parquet"])
        if up is not None:
            d = gis / sub
            d.mkdir(parents=True, exist_ok=True)
            t = d / up.name
            if not t.exists():
                t.write_bytes(up.getvalue())
                st.success(f"stored {t.name}")

with st.expander("Airspace layer metadata (mandatory for each imported airspace layer)"):
    al = sorted((gis / "airspace").glob("*.geojson")) + sorted((gis / "airspace").glob("*.gpkg"))
    if al:
        tgt = st.selectbox("Layer", [p.name for p in al])
        ref = st.text_input("Document reference (e.g. AIP ENR section / SUP / NOTAM number)")
        ddate = st.text_input("Document date (YYYY-MM-DD)")
        vfrom = st.text_input("Effective from (YYYY-MM-DD)", "")
        vto = st.text_input("Valid until (YYYY-MM-DD)", "")
        stat = st.selectbox("Verification status", ["unverified", "verified", "outdated"])
        if st.button("Save metadata"):
            try:
                airspace.save_layer_meta(gis / "airspace" / tgt, airspace.AirspaceLayerMeta(tgt, ref, ddate, vfrom or None, vto or None, stat))
                st.success("saved")
            except ValueError as e:
                st.error(str(e))

buffer_km = st.slider("Screening buffer [km]", 0.5, 30.0, 5.0)
slope_thr = st.number_input("Conditional slope threshold [°] (optional, 0 = off)", value=0.0)
if st.button("Run screening", type="primary"):
    res = {}
    def files(sub, exts):
        d = gis / sub
        return [p for p in d.glob("*") if p.suffix.lower() in exts] if d.exists() else []
    try:
        f = files("dem", (".tif", ".tiff"))
        if f:
            from awe_atlas.gis.terrain import sample_dem
            res["terrain"] = sample_dem(str(f[0]), la, lo)
    except Exception as e:  # noqa: BLE001
        st.warning(f"terrain: {e}")
    try:
        f = files("worldcover", (".tif", ".tiff"))
        if f:
            from awe_atlas.gis.landcover import sample_worldcover
            res["landcover"] = sample_worldcover(str(f[0]), la, lo)
    except Exception as e:  # noqa: BLE001
        st.warning(f"landcover: {e}")
    vec = (".geojson", ".json", ".gpkg", ".parquet")
    try:
        f = files("wdpa", vec)
        if f:
            res["protected_areas"] = protected_areas.screen(sum((read_features(p) for p in f), []), lo, la, buffer_km * 1000)
    except Exception as e:  # noqa: BLE001
        st.warning(f"protected areas: {e}")
    f = files("airspace", vec)
    res["airspace"] = airspace.screen(f, lo, la, buffer_km * 1000) if f else None
    try:
        f = files("grid", vec)
        if f:
            feats = sum((read_features(p) for p in f), [])
            lines = [x for x in feats if "Line" in x.geom_type]
            subs = [x for x in feats if "Point" in x.geom_type]
            label = "CEA (official)" if any("cea" in p.name.lower() for p in f) else "OpenStreetMap / unspecified (preliminary reference)"
            res["grid"] = grid_infrastructure.screen(lines, subs, lo, la, label)
    except Exception as e:  # noqa: BLE001
        st.warning(f"grid: {e}")
    if files("admin", vec):
        res["admin"] = {"note": "admin boundaries loaded (display only)"}
    sc = site_screening.combine(res, enabled, offshore=offshore, slope_conditional_deg=slope_thr or None)
    s["screening"] = sc.__dict__
st_folium(india_map(selected=s["site"], zoom=9), height=380, use_container_width=True, returned_objects=[])
if s["screening"]:
    sc = s["screening"]
    a, b, c = st.columns(3)
    a.markdown("**Hard exclusions**")
    a.write(sc["hard_exclusions"] or "none in assessed layers")
    b.markdown("**Conditional constraints**")
    b.write(sc["conditional_constraints"] or "none in assessed layers")
    c.markdown("**Suitability indicators**")
    c.json(sc["suitability_indicators"])
    st.markdown(f"**Not assessed:** {sc['not_assessed'] or 'none'}")
    with st.expander("Layer results"):
        st.json(json.loads(json.dumps(sc["layer_results"], default=str)))
caveat(airspace.DISCLAIMER + " Copernicus DEM is a surface model (DSM). Protected-area overlap is a conditional constraint, "
       "not an automatic legal prohibition. Distance to grid is not connection capacity.")
