"""The dashboard is now a React page served by a small Python server. This file only remains so an old `streamlit run dashboard/app.py` says so.

Start the dashboard:   python scripts/awe_cli.py dashboard-serve
"""
try:
    import streamlit as st
    st.set_page_config(page_title="India AWE Atlas")
    st.error("The dashboard has moved to a React page. Close this and run:  python scripts/awe_cli.py dashboard-serve")
except ImportError:
    print(__doc__)
