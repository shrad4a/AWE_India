"""Folium map builder for India views."""
from __future__ import annotations

import folium
import numpy as np


def india_map(sites=None, stations=None, grid_cells=None, selected=None, overlays=None, zoom=5):
    centre = [selected["lat"], selected["lon"]] if selected else [22.5, 80.0]
    m = folium.Map(location=centre, zoom_start=zoom, tiles="CartoDB positron", control_scale=True)
    if stations is not None and len(stations):
        fg = folium.FeatureGroup(name="IGRA radiosonde stations")
        for _, r in stations.iterrows():
            folium.CircleMarker([r["lat"], r["lon"]], radius=4, color="#7a4e9c", fill=True,
                                tooltip=f"{r['station_id']} {r['name']} ({r['first_year']}–{r['last_year']})").add_to(fg)
        fg.add_to(m)
    if grid_cells:
        fg = folium.FeatureGroup(name="Atmospheric grid cells")
        for (la, lo, dlat, dlon, label) in grid_cells:
            folium.Rectangle([[la - dlat / 2, lo - dlon / 2], [la + dlat / 2, lo + dlon / 2]], color="#1f5f8b", weight=1,
                             fill=False, tooltip=label).add_to(fg)
        fg.add_to(m)
    for s in sites or []:
        folium.Marker([s["lat"], s["lon"]], tooltip=s.get("name", ""), icon=folium.Icon(color="gray")).add_to(m)
    if selected:
        folium.Marker([selected["lat"], selected["lon"]], tooltip=f"Selected: {selected.get('name', '')}",
                      icon=folium.Icon(color="blue", icon="flag")).add_to(m)
    for name, gj in (overlays or {}).items():
        folium.GeoJson(gj, name=name).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def era5_cell(lat, lon, res=0.25):
    la, lo = np.round(lat / res) * res, np.round(lon / res) * res
    return (float(la), float(lo), res, res, f"ARCO-ERA5 0.25° cell centre {la:.2f}, {lo:.2f} (regridded)")


def merra2_cell(lat, lon):
    la, lo = np.round(lat / 0.5) * 0.5, np.round(lon / 0.625) * 0.625
    return (float(la), float(lo), 0.5, 0.625, f"MERRA-2 cell centre {la:.2f}, {lo:.3f}")
