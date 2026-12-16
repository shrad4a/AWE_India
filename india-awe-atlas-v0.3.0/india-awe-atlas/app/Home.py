"""India AWE Atlas — entry page.  Run:  streamlit run app/Home.py"""
from components.common import caveat, page, state

import streamlit as st

from awe_atlas.ml.profile_dataset import load_training_table
from awe_atlas.niwe import reader
from awe_atlas.niwe.atlas import load_latest
from awe_atlas.utils.configuration import output_dir

page("India AWE Atlas", "Where in India is airborne wind energy worth deploying?")
state()

st.markdown("""
**Main dataset:** NIWE India Wind Potential 150 m atlas (500 m grid). **Training/validation data:** NOAA IGRA radiosondes.
**Model:** a physics-informed neural network (PINN) extends NIWE's 150 m wind to other kite heights; a pumping-kite
energy model turns wind into modelled annual energy for every grid point; the map ranks sites.
""")
niwe = bool(reader.find_files())
igra = load_training_table() is not None
pinn = (output_dir() / "pinn" / "pinn_profile_model.npz").exists()
atlas = load_latest() is not None
st.subheader("Progress")
for done, text in [(niwe, "1. NIWE file added (page: NIWE Data)"), (igra, "2. IGRA data downloaded + training table built (page: IGRA Data)"),
                   (pinn, "3. PINN trained and cross-validated (page: PINN Model)"), (atlas, "4. India map computed (page: AWE Site Map)")]:
    st.markdown(("✅ " if done else "⬜ ") + text)
st.markdown("""
**Quantities are kept distinct:** NIWE wind = modelled atmospheric resource · PINN = modelled vertical profile ·
map energy = modelled pumping-kite cycle energy · prototype data = measurement.
""")
caveat("The AWE configuration 'demo-assumed-25m2' uses assumed kite parameters: rankings follow the wind, but absolute "
       "energy values are demonstrations until real parameters are entered (page: AWE Configuration).")
