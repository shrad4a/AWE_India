"""Shared UI helpers: path setup, page chrome, session state. No scientific calculations here."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

CSS = """
<style>
:root { --ink:#1b2430; --muted:#5b6675; --rule:#d9dee5; --accent:#1f5f8b; --warn:#9a5b00; }
html, body, [class*="css"] { font-family: "Inter", "Source Sans 3", system-ui, sans-serif; color: var(--ink); }
h1 { font-weight: 650; letter-spacing: -0.01em; border-bottom: 1px solid var(--rule); padding-bottom: .3rem; }
h2, h3 { font-weight: 600; color: var(--ink); }
.awe-kicker { color: var(--muted); font-size: .85rem; text-transform: uppercase; letter-spacing: .08em; }
.awe-quantity { display:inline-block; font-size:.72rem; padding:.05rem .45rem; border:1px solid var(--accent);
                color: var(--accent); border-radius: 3px; margin-right:.3rem; }
.awe-caveat { border-left: 3px solid var(--warn); padding: .4rem .8rem; background: #fff8ec; font-size: .9rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
"""

QUANTITY_LABELS = {
    "resource": "Atmospheric resource",
    "theoretical": "Theoretical aerodynamic power",
    "modelled": "Modelled AWE cycle energy",
    "operational": "Operationally constrained modelled energy",
    "measured": "Experimental measurement",
}


def page(title: str, kicker: str = "India AWE Atlas"):
    st.set_page_config(page_title=f"{title} · India AWE Atlas", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f'<div class="awe-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    sidebar_site()


def quantity(kind: str):
    st.markdown(f'<span class="awe-quantity">{QUANTITY_LABELS[kind]}</span>', unsafe_allow_html=True)


def caveat(text: str):
    st.markdown(f'<div class="awe-caveat">{text}</div>', unsafe_allow_html=True)


def state():
    s = st.session_state
    s.setdefault("site", {"lat": 22.25, "lon": 69.0, "name": "Pilot site (configurable)"})
    s.setdefault("sites", [])
    s.setdefault("profile_files", [])
    s.setdefault("analysis", None)
    s.setdefault("validation", None)
    s.setdefault("energy", None)
    s.setdefault("mc", None)
    s.setdefault("screening", None)
    s.setdefault("feasibility", None)
    s.setdefault("flight", None)
    s.setdefault("awe_config_id", "demo-assumed-25m2")
    return s


def sidebar_site():
    s = state()
    with st.sidebar:
        st.markdown("**Selected site**")
        st.write(f"{s['site']['name']}")
        st.caption(f"{s['site']['lat']:.4f}° N, {s['site']['lon']:.4f}° E")
        st.caption(f"Profile files in use: {len(s['profile_files'])}")
        st.caption(f"AWE configuration: {s['awe_config_id']}")
