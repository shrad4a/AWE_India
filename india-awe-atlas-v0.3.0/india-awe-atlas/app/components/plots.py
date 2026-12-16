"""Plotly figure builders (presentation only). Every axis carries units."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PALETTE = ["#1f5f8b", "#c0612b", "#3b8a5a", "#7a4e9c", "#a33a3a", "#5d6d7e", "#b38f00"]
LAYOUT = dict(template="simple_white", font=dict(family="Inter, system-ui, sans-serif", size=13),
              margin=dict(l=60, r=20, t=40, b=50), hovermode="closest")


def profile_band(summary: pd.DataFrame, title="Wind speed vs height"):
    z = summary.index.to_numpy(float)
    f = go.Figure()
    f.add_trace(go.Scatter(x=summary["p90"], y=z, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    f.add_trace(go.Scatter(x=summary["p10"], y=z, mode="lines", line=dict(width=0), fill="tonextx",
                           fillcolor="rgba(31,95,139,0.15)", name="P10–P90 of hourly values"))
    f.add_trace(go.Scatter(x=summary["mean"], y=z, mode="lines+markers", line=dict(color=PALETTE[0]), name="mean"))
    f.add_trace(go.Scatter(x=summary["p50"], y=z, mode="lines", line=dict(color=PALETTE[0], dash="dot"), name="median"))
    f.update_layout(title=title, xaxis_title="Wind speed [m s⁻¹]", yaxis_title="Height above ground [m]", **LAYOUT)
    return f


def lines_vs_height(df: pd.DataFrame, xlabel: str, title: str):
    f = go.Figure()
    for i, c in enumerate(df.index):
        f.add_trace(go.Scatter(x=df.loc[c].to_numpy(float), y=df.columns.to_numpy(float), mode="lines+markers",
                               name=str(c), line=dict(color=PALETTE[i % len(PALETTE)])))
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title="Height above ground [m]", **LAYOUT)
    return f


def heatmap(df: pd.DataFrame, xlabel, ylabel, zlabel, title):
    f = go.Figure(go.Heatmap(z=df.to_numpy(float), x=[str(c) for c in df.columns], y=[str(i) for i in df.index],
                             colorscale="Viridis", colorbar=dict(title=zlabel)))
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel, **LAYOUT)
    return f


def wind_rose(table: pd.DataFrame, title="Wind rose"):
    f = go.Figure()
    for i, col in enumerate(table.columns):
        f.add_trace(go.Barpolar(r=table[col].to_numpy() * 100, theta=table.index.astype(float), name=f"{col} m s⁻¹",
                                marker_color=PALETTE[i % len(PALETTE)]))
    f.update_layout(title=title, polar=dict(angularaxis=dict(direction="clockwise", rotation=90),
                                            radialaxis=dict(ticksuffix=" %")), **LAYOUT)
    return f


def xy(x, ys: dict, xlabel, ylabel, title, mode="lines+markers"):
    f = go.Figure()
    for i, (k, y) in enumerate(ys.items()):
        f.add_trace(go.Scatter(x=x, y=y, mode=mode, name=k, line=dict(color=PALETTE[i % len(PALETTE)])))
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel, **LAYOUT)
    return f


def bars(x, y, xlabel, ylabel, title, err=None):
    f = go.Figure(go.Bar(x=x, y=y, marker_color=PALETTE[0], error_y=dict(type="data", array=err) if err is not None else None))
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel, **LAYOUT)
    return f


def scatter_1to1(obs, mod, label, unit="m s⁻¹"):
    m = np.isfinite(obs) & np.isfinite(mod)
    lim = float(np.nanmax(np.r_[obs[m], mod[m], 1.0]))
    f = go.Figure(go.Scattergl(x=obs[m], y=mod[m], mode="markers", marker=dict(size=4, opacity=0.4, color=PALETTE[0]), name="pairs"))
    f.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", line=dict(color="#888", dash="dash"), name="1:1"))
    f.update_layout(title=f"{label} vs radiosonde", xaxis_title=f"Observed wind speed [{unit}]",
                    yaxis_title=f"{label} wind speed [{unit}]", **LAYOUT)
    return f


def histogram(x, xlabel, title, vlines: dict | None = None):
    f = go.Figure(go.Histogram(x=x, nbinsx=40, marker_color=PALETTE[0]))
    for i, (k, v) in enumerate((vlines or {}).items()):
        f.add_vline(x=v, line=dict(color=PALETTE[(i + 1) % len(PALETTE)], dash="dash"), annotation_text=k)
    f.update_layout(title=title, xaxis_title=xlabel, yaxis_title="Count [samples]", **LAYOUT)
    return f


def india_map(lat, lon, value, label, title, hover=None, size=5):
    """Scatter of values over India (no map token needed)."""
    f = go.Figure(go.Scattergeo(lat=lat, lon=lon, mode="markers", text=hover,
                                marker=dict(size=size, color=value, colorscale="Viridis", colorbar=dict(title=label), opacity=0.85)))
    f.update_geos(lataxis_range=[6, 37.5], lonaxis_range=[68, 97.5], showcountries=True, countrycolor="#888",
                  showland=True, landcolor="#f4f4f2", showocean=True, oceancolor="#e8eef3", resolution=50)
    f.update_layout(title=title, height=650, **{k: v for k, v in LAYOUT.items() if k != "hovermode"})
    return f
